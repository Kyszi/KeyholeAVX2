//! Pictures in the context (`see`): their rows from the vision encoder, and their places
//! for the rotary embedding.

use super::*;

/// The rotary frequencies 1 / base^(2i / rot), i < rot / 2, in f32 as transformers computes them
/// (`1 / base ** (arange(0, rot, 2, f32) / rot)`); `powf` need not round as torch's pow does
/// (one ulp of a frequency is 2e-3 rad at position 32,768), so a test pins them to torch's bits.
pub(super) fn frequencies(base: f64, rot: usize) -> Vec<f32> {
    (0..rot / 2).map(|i| 1.0 / (base as f32).powf((2 * i) as f32 / rot as f32)).collect()
}

/// cos and sin of a place's angle at each rotary frequency: [half cosines, half sines], in f32
/// in transformers' order of operations, the frequency times the position. Frequency i turns
/// by the position of axis i mod 3 of `axes` (t, h, w: docs/qwen4-vision.md section 6); a text
/// token's three are its one position.
pub(super) fn rope_row(inv: &[f32], axes: [usize; 3]) -> impl Iterator<Item = f32> + '_ {
    let angle = move |i: usize| axes[i % 3] as f32 * inv[i];
    (0..inv.len()).map(move |i| angle(i).cos()).chain((0..inv.len()).map(move |i| angle(i).sin()))
}

/// The rotary table of a text: [position][half cosines, half sines], each position's `rope_row`.
pub(super) fn rope_table(base: f64, rot: usize, ctx: usize) -> Vec<f32> {
    let inv = frequencies(base, rot);
    let mut table = Vec::with_capacity(ctx * rot);
    (0..ctx).for_each(|pos| table.extend(rope_row(&inv, [pos; 3])));
    table
}

/// A picture in the sequence (docs/qwen4-vision.md section 6): its rows, [ny * nx][d] as the
/// vision encoder gives them (qwen4_vision.rs), stand at the places `at`.. of the sequence
/// where a token's embedding would. The token the caller runs at each of them is the
/// picture's (`Qwen4::image_token`), which is what the n-gram layer hashes there.
#[derive(Clone)]
pub struct Picture {
    pub at: usize,
    pub nx: usize,
    pub ny: usize,
    pub rows: std::rc::Rc<Vec<f32>>,
}

/// The rotary positions (t, h, w) of the sequence's place `s` among `pictures`, which are in
/// order and apart (docs/qwen4-vision.md section 6): a picture of ny x nx tokens takes max(nx,
/// ny) positions, each of its tokens at the picture's first for t and at that plus its row
/// and its column for h and w; a text token's three are the next position. So a place and its
/// rotary position are not the same number once a picture stands before it, and everything
/// but the rotations goes by place.
pub(super) fn rotary(pictures: &[Picture], s: usize) -> [usize; 3] {
    let mut saved = 0; // the places the pictures before `s` take beyond their positions
    for p in pictures.iter().take_while(|p| p.at <= s) {
        let (n, first) = (p.nx * p.ny, p.at - saved);
        if s < p.at + n {
            return [first, first + (s - p.at) / p.nx, first + (s - p.at) % p.nx];
        }
        saved += n - p.nx.max(p.ny);
    }
    [s - saved; 3]
}

impl Qwen4 {
    /// The pictures of the sequence, in order and apart (docs/qwen4-vision.md section 6): what
    /// the runs from here on read at their places (`pictured`). They stand until the next
    /// call; a place already run keeps what it was run with, so the caller goes back
    /// (`rewind`) before a place whose picture changes.
    pub fn see(&mut self, pictures: Vec<Picture>) {
        let apart = pictures.windows(2).all(|w| w[0].at + w[0].nx * w[0].ny <= w[1].at);
        assert!(apart && pictures.iter().all(|p| p.rows.len() == p.nx * p.ny * self.d), "pictures out of order, or rows of another size than their grids");
        self.pictures = pictures;
    }

    /// The device the model runs on, for the vision encoder between two of its runs.
    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// What a picture changes in a run of `tokens` from the current position (`see`): at its
    /// places the run's `embeddings` are the picture's rows, the token there being the
    /// picture's; and the rotary table's rows are the places' own positions (`rotary`), written
    /// here for the run's places and a short run's after them, where the head drafts before
    /// the model runs. The table is by place, as everything the kernels file is, so going back
    /// needs nothing more. Until a picture is seen nothing is written and the table is a
    /// text's; from then on every run writes its rows, as those a sequence before left may be
    /// a picture's.
    pub(super) fn pictured(&mut self, tokens: &[u32], embeddings: &mut [f32]) -> io::Result<()> {
        self.turned |= !self.pictures.is_empty();
        if !self.turned {
            return Ok(());
        }
        let (d, from) = (self.d, self.pos);
        for p in &self.pictures {
            for s in p.at.max(from)..(p.at + p.nx * p.ny).min(from + tokens.len()) {
                if tokens[s - from] != self.image_token {
                    return Err(io::Error::other(format!("a picture's row stands at place {s}, and the token there is {}, not the picture's {}", tokens[s - from], self.image_token)));
                }
                embeddings[(s - from) * d..][..d].copy_from_slice(&p.rows[(s - p.at) * d..][..d]);
            }
        }
        let rows: Vec<f32> = (from..(from + tokens.len() + self.short).min(self.ctx)).flat_map(|s| rope_row(&self.turns, rotary(&self.pictures, s)).collect::<Vec<_>>()).collect();
        self.gpu.queue.write_buffer(&self.rope, (from * 2 * self.turns.len() * 4) as u64, bytes(&rows));
        Ok(())
    }

    /// What the last step's moves and the keys took out of VRAM goes back into RAM, as read
    /// ahead (`left`): what the GPU copied into `back` from there, the rest from the file.
    pub(super) fn send_back(&mut self) -> io::Result<()> {
        let left = self.leavers();
        self.store.prefetch_from(&left)
    }

    /// `send_back` before a piece whose n-gram rows the drive is still reading: the reads from the file wait until it has
    /// them (`rows_due`), unless the piece comes to wait for one. The GPU waits for the rows, and nobody for these: the 20
    /// to 40 experts that a read's keys take the VRAM of (34 to 68 MB) held up the rows' reads for 15 to 25 ms.
    /// KEYHOLE_ROWS_FIRST=0: side by side, as before.
    pub(super) fn send_back_behind(&mut self) -> io::Result<()> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var_os("KEYHOLE_ROWS_FIRST").is_none_or(|v| v != "0"));
        self.store.hold_behind(on && self.ngram_reader().reading());
        let left = self.leavers();
        self.store.prefetch_behind(&left)
    }

    /// What `send_back` gives the store: each expert that left VRAM, and where in `back` the GPU copied it, if it did.
    fn leavers(&mut self) -> Vec<(u32, Option<*const u8>)> {
        let (one, at) = (self.store.expert_bytes(), self.back.as_ref().map(|back| back.at));
        // Safety: `back` holds `moved_room` experts, and `trade` gave each its own place there.
        std::mem::take(&mut self.left).into_iter().map(|(id, k)| (id, k.zip(at).map(|(k, at)| unsafe { at.add(k * one) }))).collect()
    }
}
