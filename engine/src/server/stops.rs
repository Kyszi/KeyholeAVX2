//! The request's `stop` sequences (the OpenAI API's `stop`): where the reply's text says one of them, the
//! reply ends there, and the sequence itself and what follows it are not part of the reply. A sequence can
//! begin in one token and end in the next, so the text is checked as it is written, from the place a
//! sequence could still begin; the sequences of a request are given once and never change.
//!
//! What goes out to the client (`Stops::pass`) holds back the answer's last bytes that could still begin a
//! sequence, so that no part of a sequence is ever sent; a request without `stop` sends every piece as it
//! comes, as before.

use super::conversation::Event;

/// The sequences a request gave, and how far the text has been checked. `hit` is called with the answer's
/// text after each piece is written: it gives the place of the first sequence written, or None. The caller
/// cuts the text there and ends the reply. Where the text grew shorter under it (a turn's text truncated to
/// drop a call), the checked place comes back down with it, and the window is searched again.
pub(super) struct Stops {
    seqs: Vec<String>,
    longest: usize, // the longest sequence's bytes in UTF-8, 0 where the request gave none
    checked: usize, // the text's bytes checked so far, none of them the start or the end of a sequence
    text: String,   // the answer's text so far (`pass`), sent or held back
    sent: usize,    // its bytes sent
}

impl Stops {
    pub(super) fn new(seqs: Vec<String>) -> Self {
        let seqs: Vec<String> = seqs.into_iter().filter(|s| !s.is_empty()).collect(); // an empty one would match everywhere
        let longest = seqs.iter().map(|s| s.len()).max().unwrap_or(0);
        Stops { seqs, longest, checked: 0, text: String::new(), sent: 0 }
    }

    /// The pieces of the reply to send in place of `pieces`, and whether a sequence was written (the reply ends
    /// there: nothing of the sequence or after it is sent). The answer's text is sent but for its last
    /// `longest - 1` bytes, which could begin a sequence; what is held back goes out before any other kind of
    /// piece, and all of it with `end` (the reply ends for another reason). Without sequences: `pieces` as they are.
    pub(super) fn pass(&mut self, pieces: Vec<Event>, end: bool) -> (Vec<Event>, bool) {
        if self.longest == 0 {
            return (pieces, false);
        }
        let mut out = vec![];
        for piece in pieces {
            match piece {
                Event::Content(t) => {
                    self.text += &t;
                    let text = std::mem::take(&mut self.text);
                    let hit = self.hit(&text);
                    self.text = text;
                    if let Some(at) = hit {
                        self.send(at, &mut out);
                        return (out, true);
                    }
                    let mut safe = self.text.len().saturating_sub(self.longest - 1).max(self.sent);
                    while !self.text.is_char_boundary(safe) {
                        safe -= 1;
                    }
                    self.send(safe, &mut out);
                }
                other => {
                    self.send(self.text.len(), &mut out);
                    out.push(other);
                }
            }
        }
        if end {
            self.send(self.text.len(), &mut out);
        }
        (out, false)
    }

    /// The text up to `to` that has not gone out yet, as a piece of `out`.
    fn send(&mut self, to: usize, out: &mut Vec<Event>) {
        if to > self.sent {
            out.push(Event::Content(self.text[self.sent..to].to_string()));
            self.sent = to;
        }
    }

    /// The place of the first sequence written in `content`, or None. A sequence may begin before `checked`
    /// and end after it, so the search starts `longest - 1` bytes before: the window is floored to a
    /// character boundary. The earliest of the sequences wins: the text is cut where the first one ends.
    pub(super) fn hit(&mut self, content: &str) -> Option<usize> {
        if self.longest == 0 {
            return None;
        }
        let checked = self.checked.min(content.len());
        let mut from = checked.saturating_sub(self.longest - 1);
        while from > 0 && !content.is_char_boundary(from) {
            from -= 1;
        }
        let hit = self
            .seqs
            .iter()
            .filter_map(|s| content[from..].find(s.as_str()).map(|at| from + at))
            .min();
        self.checked = content.len();
        hit
    }
}

#[cfg(test)]
mod tests {
    use super::Stops;

    #[test]
    fn a_sequence_is_found_where_it_is_written() {
        let mut s = Stops::new(vec!["END".into(), "STOP NOW".into()]);
        assert_eq!(s.hit("hello wor"), None);
        assert_eq!(s.hit("hello world"), None);
        assert_eq!(s.hit("hello world END"), Some("hello world ".len()));
    }

    #[test]
    fn a_sequence_begun_in_one_piece_and_finished_in_the_next_is_found() {
        // "STOP NOW" begins before the newest piece and ends in it: the window of the last bytes catches it.
        let mut s = Stops::new(vec!["STOP NOW".into()]);
        assert_eq!(s.hit("the STOP"), None);
        assert_eq!(s.hit("the STOP NOW"), Some(4));
        // The earliest of two sequences wins: "END" inside "THE END" is written after "THE END" itself.
        let mut s = Stops::new(vec!["END".into(), "THE END".into()]);
        assert_eq!(s.hit("THE END"), Some(0));
    }

    #[test]
    fn the_place_is_a_character_boundary() {
        let mut s = Stops::new(vec!["x".into()]);
        assert_eq!(s.hit("café"), None);
        assert_eq!(s.hit("café x"), Some("café ".len()));
    }

    #[test]
    fn nothing_given_means_nothing_ends() {
        let mut s = Stops::new(vec![]);
        assert_eq!(s.hit("anything at all"), None);
        // An empty sequence would match everywhere and means nothing, so it never matches.
        let mut s = Stops::new(vec![String::new()]);
        assert_eq!(s.hit("anything at all"), None);
    }

    #[test]
    fn what_goes_out_never_holds_part_of_a_sequence() {
        use super::Event::{Content, Reasoning};
        let text = |events: &[super::Event]| events.iter().map(|e| if let Content(t) = e { t.as_str() } else { "" }).collect::<String>();
        // "STOP" written over three pieces: the last 3 bytes are held back each time ("bST", then "STO"), so
        // "a" then "b" go out, and nothing of the sequence is ever sent.
        let mut s = Stops::new(vec!["STOP".into(), String::new()]);
        let (a, hit) = s.pass(vec![Content("abST".into())], false);
        assert_eq!((text(&a).as_str(), hit), ("a", false));
        let (b, hit) = s.pass(vec![Content("O".into())], false);
        assert_eq!((text(&b).as_str(), hit), ("b", false));
        let (c, hit) = s.pass(vec![Content("P and on".into())], false);
        assert_eq!((text(&c).as_str(), hit), ("", true));
        // Held-back text goes out before another kind of piece, and at the end.
        let mut s = Stops::new(vec!["XYZ".into()]);
        let (a, _) = s.pass(vec![Content("hello".into()), Reasoning("r".into())], false);
        assert_eq!(a, vec![Content("hel".into()), Content("lo".into()), Reasoning("r".into())]);
        let (b, hit) = s.pass(vec![Content("XY".into())], true);
        assert_eq!((text(&b).as_str(), hit), ("XY", false));
        // Without sequences, the pieces as they come.
        let mut s = Stops::new(vec![]);
        assert_eq!(s.pass(vec![Content("ab".into())], false), (vec![Content("ab".into())], false));
    }

    #[test]
    fn text_cut_shorter_is_searched_again() {
        // A turn's text truncated under the check (to drop a call): the window comes back down with it.
        let mut s = Stops::new(vec!["NOW".into()]);
        assert_eq!(s.hit("the STOP NOW"), Some(9));
        s.hit("the"); // the text grew shorter; nothing new is written yet
        assert_eq!(s.hit("the NOW"), Some(4));
    }
}