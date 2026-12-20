//! The model's file as the searches read it: its experts' shape and packings by layer, a layer's experts as VRAM holds
//! them, and a whole matrix as VRAM holds it, each read from the file of a split that holds it.

use crate::gguf::{self, Gguf};
use crate::kquant_kernels as kk;
use crate::kquants::Kq;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const PARTS: [&str; 3] = ["gate", "up", "down"];

/// The file's experts as far as the searches take them: their shape, and for each packing of gate, up and down the
/// layers whose experts have it (unsloth's files of Qwen4-35B-A3B have several, docs/quants.md).
pub struct Model {
    pub g: Gguf,
    files: HashMap<PathBuf, File>,
    pub cols: usize,
    pub ff: usize,
    pub experts: usize,
    pub groups: Vec<([Kq; 3], Vec<usize>)>,
}

impl Model {
    /// The model whose first file (or any file of a split) is `path`, its fixed weights in the packings the load
    /// computes them in: one it repacks in Q8_0 (qwen4/fit.rs) is Q8_0 here too, and `packed` reads it so.
    pub fn open(path: &Path) -> Result<Model, String> {
        let mut g = crate::sources::read_model(path).map_err(|e| format!("{}: {e}", path.display()))?;
        // A file that holds its drafting layer as a last block counts it among its blocks: not a layer of the model.
        let int = |g: &Gguf, key: &str| g.ints.get(&format!("qwen4exp.{key}")).map_or(0, |&n| n as usize);
        let layers = int(&g, "block_count") - int(&g, "nextn_predict_layers");
        crate::qwen4::fit::fit(&mut g, layers).map_err(|e| format!("{}: {e}", path.display()))?;
        let gate = g.tensors.get("blk.0.ffn_gate_exps.weight").ok_or("a model with no experts")?;
        let (cols, ff, experts) = (gate.dims[0] as usize, gate.dims[1] as usize, gate.dims[2] as usize);
        let mut groups: Vec<([Kq; 3], Vec<usize>)> = vec![];
        for l in 0..layers {
            let kind = |p: &str| g.tensors.get(&format!("blk.{l}.ffn_{p}_exps.weight")).and_then(|t| Kq::of(t.typ));
            let (Some(gate), Some(up), Some(down)) = (kind("gate"), kind("up"), kind("down")) else {
                return Err(format!("layer {l}'s experts are not in K-quants or IQ4_XS: no shapes to search"));
            };
            if gate != up {
                return Err(format!("layer {l}'s gate and up are of two packings"));
            }
            match groups.iter_mut().find(|d| d.0 == [gate, up, down]) {
                Some(d) => d.1.push(l),
                None => groups.push(([gate, up, down], vec![l])),
            }
        }
        Ok(Model { g, files: HashMap::new(), cols, ff, experts, groups })
    }

    /// A line of what the file's experts are.
    pub fn summary(&self) -> String {
        let groups = self.groups.iter().map(|(k, l)| format!("gate and up {}, down {} in {} layers", k[0].name(), k[2].name(), l.len()));
        format!("experts {} x {}, {} a layer; {}", self.ff, self.cols, self.experts, groups.collect::<Vec<_>>().join("; "))
    }

    /// The packings of every layer's gate, up and down, in order.
    pub fn kinds(&self) -> Vec<[Kq; 3]> {
        let mut by_layer: Vec<(usize, [Kq; 3])> = self.groups.iter().flat_map(|(k, ls)| ls.iter().map(|&l| (l, *k))).collect();
        by_layer.sort_by_key(|l| l.0);
        by_layer.into_iter().map(|l| l.1).collect()
    }

    /// The layers in all.
    pub fn layers(&self) -> usize {
        self.groups.iter().map(|g| g.1.len()).sum()
    }

    pub fn matrix_bytes(&self, kinds: [Kq; 3], part: usize) -> usize {
        let kq = kinds[part];
        if part == 2 { kq.row_bytes(self.ff) * self.cols } else { kq.row_bytes(self.cols) * self.ff }
    }

    /// `len` bytes of the tensor `name` from `from` on, into `out`.
    fn bytes_of(&mut self, name: &str, from: u64, out: &mut [u8]) {
        let t = &self.g.tensors[name];
        let file = self.files.entry(t.file.clone()).or_insert_with(|| File::open(&t.file).expect("the model's file"));
        file.seek(SeekFrom::Start(t.offset + from)).expect("a seek in the model's file");
        file.read_exact(out).expect("a read of the model's file");
    }

    /// Matrix `part` of expert `e` of layer `l`, as the file stores it, into `out`.
    pub fn read(&mut self, l: usize, e: usize, part: usize, out: &mut [u8]) {
        self.bytes_of(&format!("blk.{l}.ffn_{}_exps.weight", PARTS[part]), (e * out.len()) as u64, out)
    }

    /// Layer `l`'s experts, of the packings `kinds`, as VRAM holds them (kquant_kernels::pack_expert), one after another.
    pub fn layer(&mut self, kinds: [Kq; 3], l: usize) -> Vec<u8> {
        let layout = kk::Layout::new(self.cols, self.ff, kinds);
        let mut layer = vec![0u8; self.experts * layout.bytes()];
        let mut file: Vec<Vec<u8>> = (0..3).map(|p| vec![0u8; self.matrix_bytes(kinds, p)]).collect();
        for e in 0..self.experts {
            (0..3).for_each(|p| self.read(l, e, p, &mut file[p]));
            kk::pack_expert([(&file[0], kinds[0]), (&file[1], kinds[1]), (&file[2], kinds[2])], self.cols, self.ff, &mut layer[e * layout.bytes()..][..layout.bytes()]);
        }
        layer
    }

    /// A whole matrix as VRAM holds it: a K-quant or IQ4_XS as kquant_kernels::pack lays it out, Q8_0 as kernels::split does.
    pub fn packed(&mut self, name: &str) -> Vec<u8> {
        let t = &self.g.tensors[name];
        let (kq, typ, cols, rows) = (Kq::of(t.typ), t.typ, t.dims[0] as usize, t.dims[1] as usize);
        assert!(kq.is_some() || typ == gguf::Q8_0, "{name}: a K-quant, IQ4_XS or Q8_0");
        // Through the header's own read, which repacks a tensor the load repacks (`Gguf::as_q8_0`).
        let handle = self.files.entry(t.file.clone()).or_insert_with(|| File::open(&t.file).expect("the model's file"));
        let file = self.g.bytes(handle, name, typ).expect("a tensor of the model");
        match kq {
            Some(kq) => {
                assert_eq!(file.len(), rows * kq.row_bytes(cols), "{name}");
                let mut packed = vec![0u8; kk::vram_bytes(kq, rows, cols)];
                kk::pack(kq, &file, &mut packed);
                packed
            }
            None => {
                assert_eq!(file.len(), rows * (cols / 32 * 34), "{name}");
                let mut packed = vec![0u8; file.len()];
                crate::mxfp4::split(&file, &mut packed, 2, 32);
                packed.resize(packed.len().next_multiple_of(4), 0);
                packed
            }
        }
    }
}
