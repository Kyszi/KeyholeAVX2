//! Text -> tokens: byte-level BPE from the vocabulary, merges and token types in the model file, with the
//! pre-tokenizer it names (`tokenizer.ggml.pre`): `qwen35` for Qwen3.8-Flash-Next, `qwen4`
//! for Qwen4-35B-A3B. Written to give what llama.cpp gives.
//!
//! The model file of Flash-Next asks for NFC normalization (`tokenizer.ggml.normalizer.nfc`); llama.cpp
//! applies it to SentencePiece-unigram vocabularies only, not to BPE, and neither does this tokenizer:
//! text already in NFC, which is nearly all text, is cut the same either way.

use crate::gguf::Gguf;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::Mutex;

mod letters;

pub struct Tokenizer {
    ids: HashMap<String, u32>,  // token as stored (GPT-2 style) -> number
    ranks: HashMap<String, u32>, // "left right" -> position in the merge list; lower merges first
    special: Vec<(String, u32)>, // control and user-defined tokens, as written in text, longest first
    pre: fn(&str, &mut dyn FnMut(&str)), // the pre-tokenizer: each piece of a text, in order
    /// A piece that is a token of the vocabulary as a whole is that token, whatever the merges would make of it:
    /// llama.cpp's `ignore_merges`, which it sets for the pre-tokenizer `qwen4` (the regex of `qwen35`).
    whole: bool,
    kept: Mutex<Kept>, // the texts a render encoded, with their tokens (`encode_text_kept`)
    longest: usize,    // the vocabulary's longest token, in bytes
    most_text: usize,  // the most text one render tokenizes (`bound`); usize::MAX: no bound
}

/// The texts of at least KEPT_FROM bytes that the last render and this one encoded, each with its tokens
/// (`Tokenizer::encode_text_kept`): what a render begun now may take instead of encoding again.
#[derive(Default)]
struct Kept {
    last: HashMap<String, Vec<u32>>,
    now: HashMap<String, Vec<u32>>,
}

/// Texts shorter than this are encoded again: they cost less than finding them.
const KEPT_FROM: usize = 256;

/// Whether a render takes the tokens of the texts the render before it encoded (`encode_text_kept`);
/// KEYHOLE_KEPT_TOKENS=0: every text is encoded again, as before.
fn keeps() -> bool {
    static KEEPS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KEEPS.get_or_init(|| std::env::var_os("KEYHOLE_KEPT_TOKENS").map_or(true, |v| v != "0"))
}

/// The byte a GPT-2 style vocabulary character stands for: the inverse of `gguf::text`.
fn byte_char(b: u8) -> char {
    char::from_u32(match b {
        0..=32 => 256 + b as u32,
        127..=160 => 289 + b as u32 - 127,
        173 => 323,
        _ => b as u32,
    })
    .unwrap()
}

/// What the pre-tokenizer `qwen35` tells apart: letters and marks (\p{L}, \p{M}), numbers (\p{N}),
/// whitespace (\s, the White_Space property, which is `char::is_whitespace`), anything else, and the end of the text.
#[derive(Clone, Copy, PartialEq)]
enum Class {
    Letter,
    Number,
    Space,
    Other,
    End,
}

fn class(cs: &[char], i: usize) -> Class {
    let Some(&c) = cs.get(i) else { return Class::End };
    let within = |table: &[u32]| table.partition_point(|&b| b <= c as u32) % 2 == 1;
    if within(&letters::LETTERS) {
        Class::Letter
    } else if within(&letters::NUMBERS) {
        Class::Number
    } else if c.is_whitespace() {
        Class::Space
    } else {
        Class::Other
    }
}

/// The pieces the pre-tokenizer `qwen35` cuts `text` into, step for step as llama.cpp's
/// `unicode_regex_split_custom_qwen35` does it, by the first of these that matches:
///   (?i:'s|'t|'re|'ve|'m|'ll|'d)
///   [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+      a word, with the character before it
///   \p{N}                                one digit
///    ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*       punctuation
///   \s*[\r\n]+
///   \s+(?!\S)
///   \s+
pub fn qwen_pieces(text: &str) -> Vec<String> {
    let mut out = vec![];
    qwen_pieces_each(text, &mut |piece| out.push(piece.to_string()));
    out
}

/// `qwen_pieces`, each piece given to `each` as a part of `text` as it is cut. A piece held as a string of its own
/// took some 50 bytes of RAM, which a text of digits (one a piece) has for each of its bytes: counting the tokens of
/// 10 MB of them took 0.5 GB.
pub fn qwen_pieces_each(text: &str, each: &mut dyn FnMut(&str)) {
    let cs: Vec<char> = text.chars().collect();
    let n = cs.len();
    let (mut start, mut pos, mut at) = (0, 0, 0); // `at`: where the piece begins in `text`, in bytes
    while pos < n {
        let (c, f) = (cs[pos], class(&cs, pos));
        let low = |k: usize| cs.get(pos + k).map(|c| c.to_ascii_lowercase()); // no other character lowers to these letters
        pos = if c == '\'' && matches!(low(1), Some('s' | 't' | 'm' | 'd')) {
            pos + 2
        } else if c == '\'' && matches!((low(1), low(2)), (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l'))) {
            pos + 3
        } else if c != '\r' && c != '\n' && f != Class::Number && (f == Class::Letter || class(&cs, pos + 1) == Class::Letter) {
            let mut end = pos + 1;
            while class(&cs, end) == Class::Letter {
                end += 1;
            }
            end
        } else if f == Class::Number {
            pos + 1
        } else if !matches!(if c == ' ' { class(&cs, pos + 1) } else { f }, Class::Space | Class::Letter | Class::Number) {
            let mut end = pos + (c == ' ') as usize;
            while class(&cs, end) == Class::Other {
                end += 1;
            }
            while end < n && (cs[end] == '\r' || cs[end] == '\n') {
                end += 1;
            }
            end
        } else {
            let spaces = cs[pos..].iter().take_while(|c| c.is_whitespace()).count();
            match cs[pos..pos + spaces].iter().rposition(|&c| c == '\r' || c == '\n') {
                Some(k) => pos + k + 1,
                None if spaces > 1 && pos + spaces < n => pos + spaces - 1,
                None => pos + spaces.max(1), // \s+, or a character none of the rules takes
            }
        };
        let bytes: usize = cs[start..pos].iter().map(|c| c.len_utf8()).sum();
        each(&text[at..at + bytes]);
        (start, at) = (pos, at + bytes);
    }
}

/// The pre-tokenizers the engine cuts text as (`Tokenizer::new`): the file's `tokenizer.ggml.pre`, and whether it keeps a
/// run of letters and marks whole (qwen4).
const PRE: [&str; 2] = ["qwen35", "qwen4"];

/// Whether `Tokenizer::new` can make the tokenizer of the model in `g`: a vocabulary and its merges, and a pre-tokenizer
/// the engine knows (`PRE`). Said in words where not, before anything loads: `new` panics on such a file, and a server
/// makes it only after the load.
pub fn check(g: &Gguf) -> Result<(), String> {
    if g.tokens.is_empty() || g.merges.is_empty() {
        return Err("the model file has no vocabulary or no merges (tokenizer.ggml.tokens, tokenizer.ggml.merges): it is not a complete model file".into());
    }
    match g.strings.get("tokenizer.ggml.pre").map(String::as_str) {
        Some(pre) if PRE.contains(&pre) => Ok(()),
        Some(pre) => Err(format!("the model file's pre-tokenizer (tokenizer.ggml.pre) is \"{pre}\", which the engine does not know: it cuts text as {} (Qwen4-35B-A3B's and Qwen3.8-Flash-Next's)", PRE.join(" or "))),
        None => Err(format!("the model file names no pre-tokenizer (tokenizer.ggml.pre): the engine cuts text as {} (Qwen4-35B-A3B's and Qwen3.8-Flash-Next's)", PRE.join(" or "))),
    }
}

impl Tokenizer {
    /// The tokenizer of the model in `g`; a file that `check` refuses is a panic with its words.
    pub fn new(g: &Gguf) -> Tokenizer {
        if let Err(e) = check(g) {
            panic!("{e}");
        }
        let ids = g.tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let ranks = g.merges.iter().enumerate().map(|(i, m)| (m.clone(), i as u32)).collect();
        let mut special: Vec<_> = g.tokens.iter().zip(&g.token_types).enumerate().filter(|(_, (_, &t))| t == 3 || t == 4).map(|(i, (t, _))| (t.clone(), i as u32)).collect();
        special.sort_by_key(|(t, _)| std::cmp::Reverse(t.len()));
        let (pre, whole) = match g.strings.get("tokenizer.ggml.pre").map(String::as_str) {
            Some("qwen35") => (qwen_pieces_each as fn(&str, &mut dyn FnMut(&str)), false),
            Some("qwen4") => (qwen_pieces_each as fn(&str, &mut dyn FnMut(&str)), true),
            _ => unreachable!("`check` takes no other pre-tokenizer"),
        };
        let longest = g.tokens.iter().map(|t| t.chars().count()).max().unwrap_or(1); // a vocabulary character is a byte
        Tokenizer { ids, ranks, special, pre, whole, kept: Mutex::new(Kept::default()), longest, most_text: usize::MAX }
    }

    /// From now on a render (`qwen::render`) tokenizes no more text than a prompt of `ctx` tokens could hold: `ctx`
    /// times the vocabulary's longest token (Qwen's: 128 bytes), and refuses a conversation of more (`Prompt`), which
    /// could only be refused for the context once tokenized. Tokenizing takes RAM as the text it is given: a request of
    /// 10 MB of digits took 0.5 GB, and one of the 512 MB a body may hold would have ended the engine.
    pub fn bound(&mut self, ctx: usize) {
        self.most_text = ctx.saturating_mul(self.longest);
    }

    /// The most text a render tokenizes (`bound`), and the vocabulary's longest token in bytes.
    pub fn most_text(&self) -> (usize, usize) {
        (self.most_text, self.longest)
    }

    /// A render begins (`qwen::render`): the texts the one before encoded are what it may take, and those
    /// before that are let go. The server renders a request's whole conversation, most of it the last
    /// request's: a megabyte of text took some 100 ms to encode again.
    pub fn render_begins(&self) {
        let mut kept = self.kept.lock().unwrap();
        if !kept.now.is_empty() {
            kept.last = std::mem::take(&mut kept.now);
        }
    }

    /// Lets go of every text kept (`encode_text_kept`).
    pub fn forget(&self) {
        *self.kept.lock().unwrap() = Kept::default();
    }

    /// `encode_text`, of a text the last render or this one encoded, its tokens then: the same tokens,
    /// since they are what `encode_text` gave that same text.
    pub fn encode_text_kept(&self, text: &str) -> Vec<u32> {
        if text.len() < KEPT_FROM || !keeps() {
            return self.encode_text(text);
        }
        let mut kept = self.kept.lock().unwrap();
        let (key, tokens) = match kept.last.remove_entry(text) {
            Some(found) => found,
            None => match kept.now.get(text) {
                Some(tokens) => return tokens.clone(),
                None => (text.to_string(), self.encode_text(text)),
            },
        };
        kept.now.insert(key, tokens.clone());
        tokens
    }

    /// The number of the token written `<|im_start|>`, `<|im_end|>` ...
    pub fn special(&self, name: &str) -> u32 {
        self.id(name).unwrap_or_else(|| panic!("the vocabulary has no special token {name}"))
    }

    /// The number of the special token written `name`, if the vocabulary has one.
    pub fn id(&self, name: &str) -> Option<u32> {
        self.special.iter().find(|(t, _)| t == name).map(|&(_, id)| id)
    }

    /// The special token written at the start of `text`, if one is: its length in bytes and its number.
    pub fn special_at(&self, text: &str) -> Option<(usize, u32)> {
        self.special.iter().find(|(t, _)| text.starts_with(t.as_str())).map(|(t, id)| (t.len(), *id))
    }

    /// One piece: its bytes, as vocabulary characters, joined pair by pair, best merge first: of the
    /// adjacent pairs the merge list has, the one of the lowest rank, and of two of one rank the one
    /// further left.
    ///
    /// The parts are a linked list over the piece's characters, and every pair the list has a rank
    /// for waits in a heap by rank and place. A pair whose parts changed after it went in (one of
    /// them joined another) is passed over when it comes out, and each join puts the two pairs it
    /// makes in. The heap's least valid pair is always the pair a scan of every pair would choose,
    /// so the joins and the tokens are those of a scan at every join (`bpe_rescan` in the tests), in
    /// n log n for a piece of n bytes where the scan took n² (a piece of 100,000 `=`, which a
    /// tool's result can hold, held the server for minutes).
    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        let text: String = piece.bytes().map(byte_char).collect();
        if self.whole {
            if let Some(&id) = self.ids.get(&text) {
                out.push(id);
                return;
            }
        }
        const NONE: usize = usize::MAX;
        // Each part: its bytes in `text`, the parts before and after it. A part joined into the one
        // before it is dead (`end` 0); the first part never is.
        struct Part {
            start: usize,
            end: usize,
            prev: usize,
            next: usize,
        }
        let mut parts: Vec<Part> = Vec::with_capacity(text.len());
        for (i, (start, c)) in text.char_indices().enumerate() {
            parts.push(Part { start, end: start + c.len_utf8(), prev: if i == 0 { NONE } else { i - 1 }, next: i + 1 });
        }
        if let Some(last) = parts.last_mut() {
            last.next = NONE;
        }
        let mut key = String::new();
        // Pairs by (rank, left part, right part, the right part's end when the pair went in).
        let mut heap: BinaryHeap<Reverse<(u32, usize, usize, usize)>> = BinaryHeap::new();
        let mut push = |heap: &mut BinaryHeap<_>, parts: &[Part], left: usize| {
            let Some(right) = parts.get(left).map(|p| p.next).filter(|&r| r != NONE) else { return };
            key.clear();
            (key.push_str(&text[parts[left].start..parts[left].end]), key.push(' '), key.push_str(&text[parts[right].start..parts[right].end]));
            if let Some(&rank) = self.ranks.get(&key) {
                heap.push(Reverse((rank, left, right, parts[right].end)));
            }
        };
        for left in 0..parts.len() {
            push(&mut heap, &parts, left);
        }
        while let Some(Reverse((_, left, right, end))) = heap.pop() {
            // Still the pair it was: the left part not joined into another and still before the right
            // one, which has not joined the part after it.
            if parts[left].end == 0 || parts[left].next != right || parts[right].end != end {
                continue;
            }
            let next = parts[right].next;
            (parts[left].end, parts[left].next) = (end, next);
            parts[right].end = 0;
            if next != NONE {
                parts[next].prev = left;
            }
            push(&mut heap, &parts, parts[left].prev);
            push(&mut heap, &parts, left);
        }
        let mut at = if parts.is_empty() { NONE } else { 0 };
        while at != NONE {
            let p = &text[parts[at].start..parts[at].end];
            match self.ids.get(p) {
                Some(&id) => out.push(id),
                None => out.extend(p.chars().map(|c| self.ids[&c.to_string()])), // as llama.cpp: byte by byte
            }
            at = parts[at].next;
        }
    }

    /// Text to tokens. Special tokens written out in full (`<|im_start|>`) are single tokens.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = vec![];
        let mut plain = 0; // where the text since the last special token starts
        let mut i = 0;
        while i < text.len() {
            match self.special_at(&text[i..]) {
                Some((len, id)) => {
                    out.extend(self.encode_text(&text[plain..i]));
                    out.push(id);
                    i += len;
                    plain = i;
                }
                None => i += text[i..].chars().next().unwrap().len_utf8(),
            }
        }
        out.extend(self.encode_text(&text[plain..]));
        out
    }

    /// Text to tokens, all of it as text: `<|im_end|>` written in it is ordinary text, not the special token.
    pub fn encode_text(&self, text: &str) -> Vec<u32> {
        let mut out = vec![];
        (self.pre)(text, &mut |p| self.bpe(p, &mut out));
        out
    }
}

/// Today's date as YYYY-MM-DD (UTC), for the system message.
pub fn today() -> String {
    let days = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64 / 86400;
    let (z, era) = (days + 719468, (days + 719468).div_euclid(146097));
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    format!("{:04}-{m:02}-{d:02}", yoe + era * 400 + (m <= 2) as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file whose pre-tokenizer the engine does not know, or that has no vocabulary, is said by `check` in words, before
    /// a load: `new` panicked on it, and a server makes its tokenizer after the load.
    #[test]
    fn an_unknown_pre_tokenizer_is_said_before_the_load() {
        let mut g = Gguf { ints: Default::default(), floats: Default::default(), strings: Default::default(), arrays: Default::default(), tokens: vec!["a".into(), "b".into()], merges: vec!["a b".into()], token_types: vec![1, 1], tensors: Default::default(), taken: Default::default(), lora: None, promoted: Default::default(), converted: Default::default() };
        for pre in PRE {
            g.strings.insert("tokenizer.ggml.pre".into(), pre.into());
            assert_eq!(check(&g), Ok(()));
        }
        g.strings.insert("tokenizer.ggml.pre".into(), "llama-bpe".into());
        assert_eq!(check(&g).unwrap_err(), "the model file's pre-tokenizer (tokenizer.ggml.pre) is \"llama-bpe\", which the engine does not know: it cuts text as qwen35 or qwen4 (Qwen4-35B-A3B's and Qwen3.8-Flash-Next's)");
        g.strings.remove("tokenizer.ggml.pre");
        assert!(check(&g).unwrap_err().starts_with("the model file names no pre-tokenizer"));
        g.merges.clear();
        assert!(check(&g).unwrap_err().starts_with("the model file has no vocabulary or no merges"));
    }

    #[test]
    fn qwen_rule() {
        let cut = |s: &str| qwen_pieces(s);
        assert_eq!(cut("Hello, world!"), ["Hello", ",", " world", "!"]);
        assert_eq!(cut("123 4567"), ["1", "2", "3", " ", "4", "5", "6", "7"]); // one digit a piece
        assert_eq!(cut("don't I'LL"), ["don", "'t", " I", "'LL"]);
        assert_eq!(cut("a\n\n  b  \n"), ["a", "\n\n", " ", " b", "  \n"]);
        assert_eq!(cut("x  y\tz"), ["x", " ", " y", "\tz"]);
        assert_eq!(cut("end.\n"), ["end", ".\n"]);
        assert_eq!(cut("<|im_start|>"), ["<|", "im", "_start", "|>"]);
        assert_eq!(cut("  😀😀 "), [" ", " 😀😀", " "]);
        assert_eq!(cut("e\u{301}t\u{e9} नमस्ते"), ["e\u{301}t\u{e9}", " नमस्ते"]); // marks belong to the word
        assert_eq!(cut("Ⅻ½"), ["Ⅻ", "½"]); // letter numbers and fractions are numbers
        assert_eq!(cut("\u{2ebf0}\u{3000}x"), ["\u{2ebf0}", "\u{3000}x"]); // a letter of Unicode 15.1; an ideographic space
    }

    /// `encode_text_kept` gives what `encode_text` gives, over renders of texts that share most of their
    /// pieces with the render before: the same, edited inside, cut shorter, a prefix of another, repeated.
    #[test]
    fn kept_texts_are_encoded_as_anew() {
        let mut ids: HashMap<String, u32> = (0..=255u8).map(|b| (byte_char(b).to_string(), b as u32)).collect();
        let mut ranks = HashMap::new();
        for (r, (a, b)) in [("a", "b"), ("ab", "c"), ("Ġ", "a"), ("x", "y"), ("Ġ", "x")].into_iter().enumerate() {
            ranks.insert(format!("{a} {b}"), r as u32);
            let n = ids.len() as u32;
            ids.entry(format!("{a}{b}")).or_insert(n);
        }
        let tok = Tokenizer { ids, ranks, special: vec![], pre: qwen_pieces_each, whole: true, kept: Mutex::new(Kept::default()), longest: 2, most_text: usize::MAX };
        let mut state = 3u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        let letters = ['a', 'b', 'c', 'x', 'y', ' ', '\n', 'é', '1'];
        let mut text = |n: usize| -> String { (0..n).map(|_| letters[next() % letters.len()]).collect() };
        let mut texts: Vec<String> = (0..40).map(|i| text(if i % 3 == 0 { 50 } else { 300 + i * 7 })).collect();
        for round in 0..30 {
            match round % 5 {
                0 => {
                    let k = round % texts.len();
                    let half = (texts[k].len() / 2..).find(|&i| texts[k].is_char_boundary(i)).unwrap();
                    texts[k].insert_str(half, "xy"); // an edit inside a text
                }
                1 => texts.truncate(texts.len() - 3), // a conversation shorter than the last
                2 => {
                    let k = round % texts.len();
                    let cut = (texts[k].len() / 3..).find(|&i| texts[k].is_char_boundary(i)).unwrap();
                    texts[k].truncate(cut); // a text that is a prefix of the one before
                }
                3 => {
                    let first = texts[0].clone();
                    texts.push(first); // the same text twice in one render
                }
                _ => texts.extend((0..4).map(|_| text(400))),
            }
            tok.render_begins();
            for t in &texts {
                assert_eq!(tok.encode_text_kept(t), tok.encode_text(t), "round {round}");
            }
        }
    }

    /// The merges as they were done before the heap (`Tokenizer::bpe`): every pair of the piece looked up
    /// at every join, the lowest rank joined, of two of one rank the one further left. n² for a piece of n
    /// bytes; the reference the heap's merges are held to.
    fn bpe_rescan(tok: &Tokenizer, piece: &str, out: &mut Vec<u32>) {
        let mut parts: Vec<String> = piece.bytes().map(|b| byte_char(b).to_string()).collect();
        if tok.whole {
            if let Some(&id) = tok.ids.get(&parts.concat()) {
                out.push(id);
                return;
            }
        }
        let mut key = String::new();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for k in 0..parts.len().saturating_sub(1) {
                key.clear();
                (key.push_str(&parts[k]), key.push(' '), key.push_str(&parts[k + 1]));
                if let Some(&r) = tok.ranks.get(&key) {
                    if best.is_none_or(|(b, _)| r < b) {
                        best = Some((r, k));
                    }
                }
            }
            let Some((_, k)) = best else { break };
            let right = parts.remove(k + 1);
            parts[k].push_str(&right);
        }
        for p in parts {
            match tok.ids.get(&p) {
                Some(&id) => out.push(id),
                None => out.extend(p.chars().map(|c| tok.ids[&c.to_string()])),
            }
        }
    }

    /// `encode_text` with the scan's merges.
    fn encode_rescan(tok: &Tokenizer, text: &str) -> Vec<u32> {
        let mut out = vec![];
        (tok.pre)(text, &mut |p| bpe_rescan(tok, p, &mut out));
        out
    }

    /// One piece by both: the same tokens.
    fn same_piece(tok: &Tokenizer, piece: &str, what: &str) {
        let (mut heap, mut scan) = (vec![], vec![]);
        tok.bpe(piece, &mut heap);
        bpe_rescan(tok, piece, &mut scan);
        assert_eq!(heap, scan, "{what}: {} bytes", piece.len());
    }

    /// A tokenizer of the 256 bytes and these merges (each two tokens in vocabulary characters), ranked in their
    /// order as `Tokenizer::new` ranks a file's. The token a merge makes is in the vocabulary unless `kept` says no.
    fn made(merges: &[(String, String)], whole: bool, kept: impl Fn(usize) -> bool) -> Tokenizer {
        let mut ids: HashMap<String, u32> = (0..=255u8).map(|b| (byte_char(b).to_string(), b as u32)).collect();
        let mut ranks = HashMap::new();
        for (r, (a, b)) in merges.iter().enumerate() {
            ranks.insert(format!("{a} {b}"), r as u32);
            let n = ids.len() as u32;
            if kept(r) {
                ids.entry(format!("{a}{b}")).or_insert(n);
            }
        }
        Tokenizer { ids, ranks, special: vec![], pre: qwen_pieces_each, whole, kept: Mutex::new(Kept::default()), longest: 2, most_text: usize::MAX }
    }

    struct Draws(u64);

    impl Draws {
        fn next(&mut self, below: usize) -> usize {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) % below as u64) as usize
        }
    }

    /// `count` merges over the vocabulary characters of `sample`'s bytes, drawn: each joins two tokens made
    /// before (a byte's, or an earlier merge's), the shorter more often, so that merges overlap, chain and
    /// compete for the same bytes as a real list's do.
    fn drawn_merges(sample: &str, count: usize, draws: &mut Draws) -> Vec<(String, String)> {
        let mut made: Vec<String> = sample.bytes().map(|b| byte_char(b).to_string()).collect();
        (made.sort(), made.dedup());
        let mut merges = vec![];
        for _ in 0..count {
            let mut one = || {
                let k = draws.next(made.len());
                let other = draws.next(made.len());
                if made[other].len() < made[k].len() { other } else { k }
            };
            let (a, b) = (one(), one());
            let (a, b) = (made[a].clone(), made[b].clone());
            made.push(format!("{a}{b}"));
            merges.push((a, b));
        }
        merges
    }

    /// A text of `n` characters drawn from `letters`.
    fn drawn_text(letters: &[char], n: usize, draws: &mut Draws) -> String {
        (0..n).map(|_| letters[draws.next(letters.len())]).collect()
    }

    /// The heap's merges give the scan's tokens: for merges drawn over a few letters, on pieces of them drawn
    /// at random, runs of one letter, two letters in turn, and through the pre-tokenizer; with the piece taken
    /// whole where the vocabulary has it and without; with some merges' tokens missing from the vocabulary.
    #[test]
    fn the_heaps_merges_are_the_scans() {
        let mut draws = Draws(7);
        let letters = ['a', 'b', '=', ' ', '\0', '\n', 'é', '中'];
        let sample: String = letters.iter().collect();
        for round in 0..40 {
            let merges = drawn_merges(&sample, 20 + round * 10, &mut draws);
            let missing = round % 4; // every fourth, third or second merge's token missing, or none
            let tok = made(&merges, round % 2 == 0, |r| missing == 0 || r % (missing + 1) != 0);
            for i in 0..30 {
                let n = draws.next(if i % 5 == 0 { 600 } else { 40 });
                same_piece(&tok, &drawn_text(&letters, n, &mut draws), &format!("round {round}, piece {i}"));
            }
            for &c in &letters {
                same_piece(&tok, &c.to_string().repeat(1 + draws.next(700)), &format!("round {round}, a run of {c:?}"));
            }
            for pair in letters.windows(2) {
                same_piece(&tok, &pair.iter().collect::<String>().repeat(1 + draws.next(300)), &format!("round {round}, {pair:?} in turn"));
            }
            let text = drawn_text(&letters, 2000, &mut draws);
            assert_eq!(tok.encode_text(&text), encode_rescan(&tok, &text), "round {round}, a text");
        }
    }

    /// Pieces that hold every character U+0000 to U+02FF (and so every byte UTF-8 text can hold), text of many
    /// scripts, a piece that merges into one token, and one that no merge touches.
    #[test]
    fn every_byte_and_many_scripts() {
        let mut draws = Draws(11);
        let all: String = (0..=0x2ffu32).filter_map(char::from_u32).collect();
        let scripts = "Hello wörld, Привет мир, Γειά σου κόσμε, مرحبا بالعالم, שלום עולם, नमस्ते दुनिया, 你好世界, こんにちは世界, 안녕하세요 세계, สวัสดีชาวโลก, e\u{301}\u{302} 😀👍🏽 \t\r\n 123 Ⅻ½ ";
        let letters: Vec<char> = scripts.chars().chain(all.chars().step_by(7)).collect();
        for round in 0..10 {
            let merges = drawn_merges(&format!("{all}{scripts}"), 300 + 200 * round, &mut draws);
            let tok = made(&merges, round % 2 == 1, |r| r % 5 != 0);
            same_piece(&tok, &all, &format!("round {round}, every character to U+02FF"));
            let text = drawn_text(&letters, 20_000, &mut draws);
            assert_eq!(tok.encode_text(&text), encode_rescan(&tok, &text), "round {round}, many scripts");
            for (a, b) in merges.iter().rev().take(20) {
                // The bytes of a merge's token, where they are text: joined into it, or as far as lower merges take them.
                if let Ok(piece) = String::from_utf8(format!("{a}{b}").chars().map(gguf_byte).collect()) {
                    same_piece(&tok, &piece, &format!("round {round}, a merge's bytes"));
                }
            }
        }
        // A piece every merge of a chain joins into one token, and one no merge touches.
        let chain: Vec<(String, String)> = ["ab", "abc", "abcd", "abcde"].iter().map(|t| (t[..t.len() - 1].to_string(), t[t.len() - 1..].to_string())).collect();
        let merges: Vec<(String, String)> = [("a".to_string(), "b".to_string())].into_iter().chain(chain.into_iter().skip(1)).collect();
        let tok = made(&merges, false, |_| true);
        let (mut one, mut none) = (vec![], vec![]);
        tok.bpe("abcde", &mut one);
        tok.bpe("edcba", &mut none);
        assert_eq!((one, none), (vec![256 + 3], "edcba".bytes().map(u32::from).collect::<Vec<_>>()));
        same_piece(&tok, "abcde", "all merges");
        same_piece(&tok, "edcba", "no merge");
    }

    /// The byte a vocabulary character of `byte_char` stands for.
    fn gguf_byte(c: char) -> u8 {
        (0..=255u8).find(|&b| byte_char(b) == c).unwrap()
    }

    /// A run of 100,000 `=` (one piece of punctuation) under merges that join it two by two up to 64 at a
    /// time, as a model's list does: in a second at most. The scan looks up some n²/2 pairs for the first
    /// round of joins alone, 5·10⁹ here, which no second holds.
    #[test]
    fn a_long_run_of_one_character_is_cut_in_time() {
        let mut merges = vec![];
        let mut run = byte_char(b'=').to_string();
        for _ in 0..6 {
            merges.push((run.clone(), run.clone()));
            run = run.repeat(2);
        }
        let tok = made(&merges, false, |_| true);
        let text = "=".repeat(100_000);
        let t = std::time::Instant::now();
        let tokens = tok.encode_text(&text);
        let took = t.elapsed();
        // 1,562 tokens of 64 and one of 32.
        assert_eq!((tokens.len(), tokens[0], tokens[1562]), (1563, 256 + 5, 256 + 4));
        assert!(took < std::time::Duration::from_secs(1), "100,000 of one character took {took:?}");
        let short = "=".repeat(3000);
        assert_eq!(tok.encode_text(&short), encode_rescan(&tok, &short));
    }

    /// With KEYHOLE_TOK_MODEL=MODEL.gguf, a file of a model the engine runs: under that model's vocabulary and
    /// merges, the texts of the tracked fixtures (`qwen-texts.bin`, `qwen-requests.bin`) and hard cases (runs
    /// of one character, two in turn, every character to U+02FF, many scripts) give the scan's tokens. Prints
    /// what a run of `=` takes by each.
    #[test]
    fn the_models_vocabulary_gives_the_scans_tokens() {
        let Some(model) = std::env::var_os("KEYHOLE_TOK_MODEL") else {
            println!("the_models_vocabulary_gives_the_scans_tokens: KEYHOLE_TOK_MODEL is not set; nothing checked");
            return;
        };
        let g = crate::gguf::read(std::path::Path::new(&model)).unwrap();
        let tok = Tokenizer::new(&g);
        let mut texts: Vec<String> = vec![];
        for file in ["qwen-texts.bin", "qwen-requests.bin"] {
            let words: Vec<u32> = std::fs::read(format!("{}/fixtures/{file}", env!("CARGO_MANIFEST_DIR"))).unwrap().chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            let mut at = 1;
            for _ in 0..words[0] {
                let len = words[at] as usize;
                texts.push(crate::gguf::text(&g.tokens, &words[at + 1..at + 1 + len]));
                at += 1 + len;
            }
        }
        let fixtures = texts.len();
        for c in ['=', ' ', '\0', '-', 'a', '\n', '#', '\u{fffd}', '中'] {
            texts.push(c.to_string().repeat(3000));
        }
        for pair in ["ab", "=-", " \n", "a ", "中文"] {
            texts.push(pair.repeat(1500));
        }
        texts.push((0..=0x2ffu32).filter_map(char::from_u32).collect());
        let mut draws = Draws(5);
        let letters: Vec<char> = "Hello wörld, Привет мир, Γειά σου, مرحبا, שלום, नमस्ते, 你好世界, こんにちは, 안녕하세요, สวัสดี, 😀👍🏽\t\r\n 123 {}();=<>\"'".chars().collect();
        texts.push(drawn_text(&letters, 200_000, &mut draws));
        let mut cut = 0;
        for (i, text) in texts.iter().enumerate() {
            assert_eq!(tok.encode_text(text), encode_rescan(&tok, text), "text {i} ({} bytes)", text.len());
            cut += text.len();
        }
        println!("{} texts ({fixtures} of the fixtures), {cut} bytes: the same tokens", texts.len());
        // The fixtures' texts by each, the best of five: what the heap costs ordinary text.
        let best = |encode: &dyn Fn(&str) -> Vec<u32>| {
            (0..5).map(|_| {
                let t = std::time::Instant::now();
                texts[..fixtures].iter().for_each(|text| drop(encode(text)));
                t.elapsed()
            }).min().unwrap()
        };
        let bytes: usize = texts[..fixtures].iter().map(String::len).sum();
        println!("the fixtures' {bytes} bytes: the heap {:?}, the scan {:?}", best(&|t| tok.encode_text(t)), best(&|t| encode_rescan(&tok, t)));
        for n in [10_000, 20_000] {
            let run = "=".repeat(n);
            let t = std::time::Instant::now();
            let scan = encode_rescan(&tok, &run);
            let took = t.elapsed();
            assert_eq!(tok.encode_text(&run), scan);
            println!("{n} of '=': the scan {took:?}");
        }
        for n in [100_000, 1_000_000] {
            let run = "=".repeat(n);
            let t = std::time::Instant::now();
            let tokens = tok.encode_text(&run);
            println!("{n} of '=': the heap {:?}, {} tokens", t.elapsed(), tokens.len());
        }
    }

    #[test]
    fn date() {
        assert_eq!(today().len(), 10);
    }
}
