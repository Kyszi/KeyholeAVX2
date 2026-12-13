//! `engine run ... --foresight OUT.bin` (off unless asked for): for lab/foresight.py, which asks
//! whether a small network could name a written token's misses (the picks VRAM does not hold)
//! before the token is run, from what the model has computed already. For every written position
//! it records the experts' input h′ of every layer (the router's input), the picks, and which
//! experts VRAM held when the pass that ran it began.
//!
//! Nothing of the run's own work changes: the command sets the existing `record` (as `verify` does:
//! h′ of every layer copied out where the CPU's part takes it, 126 MB of VRAM for the record's
//! room) once the prompt is read, and between two passes reads the picks (`routed`), h′ (`inputs`)
//! and where each expert is (`Qwen4::vram_held`). Without the flag none of it runs. With it a token
//! costs the copies and the file's writes, so the tok/s of a traced run is not the engine's.
//!
//! A pick counts as a miss when VRAM did not hold its expert as the pass began: a move that lands
//! during the pass counts as VRAM's where the map had it already, so the misses are VRAM's as the
//! host's map saw them, not to the microsecond.
//!
//! OUT.bin, little-endian: b"KHFS", u32 version (1), layers, used, experts, d, the prompt's
//! length; then a record a written position: u32 position, u32 the token run there, u32 the pass
//! it was run in (from 0), u8 [layers * experts / 8] the experts VRAM held as the pass began (bit
//! e % 8 of byte (layer * experts + e) / 8), u16 [layers][used] the picks (best first), f32
//! [layers][d] h′.
//!
//! `engine run ... --passes OUT.bin` (`Passes`, below) records instead every position of every
//! run, the ones taken back too, VRAM's experts as each run began, and the moves.

use super::*;

pub(super) struct Foresight {
    out: io::BufWriter<File>,
    shape: [usize; 4], // layers, used, experts, d
    passes: u32,
}

impl Foresight {
    pub(super) fn create(path: &Path, m: &Qwen4, prompt: usize) -> io::Result<Foresight> {
        Foresight::with(File::create(path)?, [m.layers, m.used, m.experts, m.d], prompt)
    }

    fn with(file: File, shape: [usize; 4], prompt: usize) -> io::Result<Foresight> {
        assert!(shape[2] % 8 == 0, "a layer's experts in whole bytes of the map");
        let mut out = io::BufWriter::with_capacity(1 << 22, file);
        out.write_all(b"KHFS")?;
        for v in [1, shape[0], shape[1], shape[2], shape[3], prompt] {
            out.write_all(&(v as u32).to_le_bytes())?;
        }
        Ok(Foresight { out, shape, passes: 0 })
    }

    /// The pass just run from position `first` on, which began with VRAM holding `held`
    /// (`Qwen4::vram_held`); `token` gives the token run at a position.
    pub(super) fn pass(&mut self, m: &Qwen4, held: &[u8], first: usize, token: impl Fn(usize) -> u32) -> io::Result<usize> {
        self.rows(held, &m.routed, &m.inputs, first, token)
    }

    /// `pass` of its numbers: the picks [position][layer][used] and h′ [position][layer][d].
    /// Returns the records written.
    fn rows(&mut self, held: &[u8], routed: &[u32], inputs: &[f32], first: usize, token: impl Fn(usize) -> u32) -> io::Result<usize> {
        let [layers, used, experts, d] = self.shape;
        let count = routed.len() / (layers * used);
        assert_eq!(held.len(), layers * experts / 8, "--foresight: the map of VRAM's experts");
        assert_eq!(inputs.len(), count * layers * d, "--foresight: h′ of every position the pass kept (`record`)");
        for t in 0..count {
            for v in [first + t, token(first + t) as usize, self.passes as usize] {
                self.out.write_all(&(v as u32).to_le_bytes())?;
            }
            self.out.write_all(held)?;
            let picks: Vec<u8> = routed[t * layers * used..][..layers * used].iter().flat_map(|&e| (e as u16).to_le_bytes()).collect();
            self.out.write_all(&picks)?;
            self.out.write_all(bytes(&inputs[t * layers * d..][..layers * d]))?;
        }
        self.passes += 1;
        Ok(count)
    }

    pub(super) fn finish(mut self) -> io::Result<()> {
        self.out.flush()
    }
}

/// `engine run ... --passes OUT.bin` (off unless asked for): for lab/placement.py, which replays
/// the moves' rule (moves.rs `trade_plan`, tiers.rs `Recent` and `trades`) on what a reply's runs
/// picked, and asks which experts other rules would have kept in VRAM. Unlike `--foresight` it
/// records every position a checking run computed, the ones taken back too (each costs the CPU
/// the reads of its RAM experts), and no h′ (`record` stays off, so nothing of the run's own work
/// changes); and the moves the engine made, to check the replay against.
///
/// OUT.bin, little-endian: b"KHPS", u32 version (1), layers, used, experts, the prompt's length,
/// the most moves a position (as `trade_plan` takes it), the most a call (`moved_room`), whether
/// the moves arrive late (`late_on`); f32 [layers * experts] `Recent::of` of every expert as the
/// reply begins. Then events, in the order they happen, each a u32 tag and its words:
/// 1, a run of the model begins (after `arrive` and `make_room`): u32 the experts neither VRAM nor
/// RAM holds, u8 [layers * experts / 8] the experts VRAM holds (as `vram_held`);
/// 2, its layers are done: u32 positions, u16 [positions][layers][used] the picks (u16::MAX none);
/// 3, the positions of it that stay (a checking run's `take_back`, or 1): u32;
/// 4, a call of `trade_plan`: u32 its positions (the first ones of the last run's picks), u32
/// pairs, then each pair's u32 position in the call, u32 the expert that comes, u32 the one that
/// leaves (numbered layer * experts + expert).
pub(super) struct Passes {
    out: io::BufWriter<File>,
}

impl Passes {
    pub(super) fn create(path: &Path, m: &mut Qwen4, prompt: usize) -> io::Result<Passes> {
        let mut out = io::BufWriter::with_capacity(1 << 22, File::create(path)?);
        out.write_all(b"KHPS")?;
        let late = m.late_on();
        let moves = match (m.moves == BY_MODE, late) {
            (true, true) => LATE_MOVES.max(MOVES[m.no_wait as usize]),
            (true, false) => MOVES[m.no_wait as usize],
            (false, _) => m.moves,
        };
        for v in [1, m.layers, m.used, m.experts, prompt, moves, m.moved_room, late as usize] {
            out.write_all(&(v as u32).to_le_bytes())?;
        }
        let scores: Vec<f32> = (0..m.slot.len() as u32).map(|id| m.recent.of(id)).collect();
        out.write_all(bytes(&scores))?;
        m.passes = Some(vec![]);
        Ok(Passes { out })
    }

    /// What the runs and the moves did since the last call, written out.
    pub(super) fn drain(&mut self, m: &mut Qwen4) -> io::Result<()> {
        if let Some(log) = m.passes.as_mut() {
            self.out.write_all(log)?;
            log.clear();
        }
        Ok(())
    }

    pub(super) fn finish(mut self, m: &mut Qwen4) -> io::Result<()> {
        self.drain(m)?;
        m.passes = None;
        self.out.flush()
    }
}

impl Qwen4 {
    fn passes_put(&mut self, words: &[u32]) {
        if let Some(log) = self.passes.as_mut() {
            words.iter().for_each(|w| log.extend_from_slice(&w.to_le_bytes()));
        }
    }

    /// --passes: a run of the model begins, with VRAM's experts as `slot` has them.
    pub(super) fn passes_begun(&mut self) {
        if self.passes.is_none() {
            return;
        }
        let missing = (0..self.slot.len()).filter(|&id| self.slot[id] == NONE && !self.store.holds(id as u32)).count();
        let held = self.vram_held();
        self.passes_put(&[1, missing as u32]);
        self.passes.as_mut().expect("checked above").extend_from_slice(&held);
    }

    /// --passes: the run's layers are done, `routed` holds every position's picks.
    pub(super) fn passes_picked(&mut self) {
        if let Some(log) = self.passes.as_mut() {
            let positions = self.routed.len() / (self.layers * self.used);
            [2, positions as u32].iter().for_each(|w| log.extend_from_slice(&w.to_le_bytes()));
            log.extend(self.routed.iter().flat_map(|&e| (e.min(u16::MAX as u32) as u16).to_le_bytes()));
        }
    }

    /// --passes: of the last run, the first `kept` positions stay.
    pub(super) fn passes_kept(&mut self, kept: usize) {
        self.passes_put(&[3, kept as u32]);
    }

    /// --passes: a call of `trade_plan` over `positions` positions moved `pairs`, each (position
    /// in the call, the one that comes, the one that leaves).
    pub(super) fn passes_moved(&mut self, positions: usize, pairs: &[[u32; 3]]) {
        if self.passes.is_none() {
            return;
        }
        self.passes_put(&[4, positions as u32, pairs.len() as u32]);
        let words: Vec<u32> = pairs.iter().flatten().copied().collect();
        self.passes_put(&words);
    }

    /// Which experts VRAM holds now (`slot`), a bit each: bit e % 8 of byte (layer * experts + e) / 8.
    pub(super) fn vram_held(&self) -> Vec<u8> {
        let mut held = vec![0u8; self.slot.len().div_ceil(8)];
        for (i, _) in self.slot.iter().enumerate().filter(|(_, &s)| s != NONE) {
            held[i / 8] |= 1 << (i % 8);
        }
        held
    }
}

#[cfg(test)]
mod tests {
    use super::Foresight;

    /// A file of two passes in the layout lab/foresight.py reads (its `--self-check FILE` reads
    /// this one back: KEYHOLE_FORESIGHT_TEST=FILE keeps it). CPU only.
    #[test]
    fn two_passes_are_written_as_the_lab_reads_them() {
        let (layers, used, experts, d) = (3usize, 2usize, 16usize, 4usize);
        let path = std::env::var_os("KEYHOLE_FORESIGHT_TEST").map_or_else(|| std::env::temp_dir().join("keyhole-foresight-test.bin"), Into::into);
        let mut f = Foresight::with(std::fs::File::create(&path).unwrap(), [layers, used, experts, d], 5).unwrap();
        let held = [0b0000_0101u8, 0, 0xff, 0, 0, 0x80];
        // Pass 0: one position (5); pass 1: two (6, 7). Pick e of layer l at position p: (p + l + k) % experts; h′ = p + l + i / 10.
        for (first, count) in [(5usize, 1usize), (6, 2)] {
            let routed: Vec<u32> = (0..count).flat_map(|t| (0..layers).flat_map(move |l| (0..used).map(move |k| ((first + t + l + k) % experts) as u32))).collect();
            let inputs: Vec<f32> = (0..count).flat_map(|t| (0..layers).flat_map(move |l| (0..d).map(move |i| (first + t + l) as f32 + i as f32 / 10.0))).collect();
            assert_eq!(f.rows(&held, &routed, &inputs, first, |p| 1000 + p as u32).unwrap(), count);
        }
        f.finish().unwrap();
        let file = std::fs::read(&path).unwrap();
        let record = 12 + layers * experts / 8 + 2 * layers * used + 4 * layers * d;
        assert_eq!(file.len(), 28 + 3 * record);
        let word = |at: usize| u32::from_le_bytes(file[at..at + 4].try_into().unwrap());
        assert_eq!((&file[..4], word(4), word(8), word(12), word(16), word(20), word(24)), (&b"KHFS"[..], 1, 3, 2, 16, 4, 5));
        let last = 28 + 2 * record;
        assert_eq!((word(last), word(last + 4), word(last + 8)), (7, 1007, 1));
        assert_eq!(&file[last + 12..last + 18], &held);
        assert_eq!(u16::from_le_bytes(file[last + 18 + 2..last + 18 + 4].try_into().unwrap()), 8, "position 7, layer 0, second pick");
        let h = last + 18 + 2 * layers * used;
        assert_eq!(f32::from_le_bytes(file[h + 4..h + 8].try_into().unwrap()), 7.1);
        if std::env::var_os("KEYHOLE_FORESIGHT_TEST").is_none() {
            let _ = std::fs::remove_file(&path);
        }
    }
}
