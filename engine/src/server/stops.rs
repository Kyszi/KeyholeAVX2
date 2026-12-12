//! The request's `stop` sequences (the OpenAI API's `stop`): where the reply's text says one of them, the
//! reply ends there, and the sequence itself and what follows it are not part of the reply. A sequence can
//! begin in one token and end in the next, so the text is checked as it is written, from the place a
//! sequence could still begin; the sequences of a request are given once and never change.

/// The sequences a request gave, and how far the text has been checked. `hit` is called with the answer's
/// text after each piece is written: it gives the place of the first sequence written, or None. The caller
/// cuts the text there and ends the reply. Where the text grew shorter under it (a turn's text truncated to
/// drop a call), the checked place comes back down with it, and the window is searched again.
pub(super) struct Stops {
    seqs: Vec<String>,
    longest: usize, // the longest sequence's bytes in UTF-8, 0 where the request gave none
    checked: usize, // the text's bytes checked so far, none of them the start or the end of a sequence
}

impl Stops {
    pub(super) fn new(seqs: Vec<String>) -> Self {
        let longest = seqs.iter().map(|s| s.len()).max().unwrap_or(0);
        Stops { seqs, longest, checked: 0 }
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
    fn text_cut_shorter_is_searched_again() {
        // A turn's text truncated under the check (to drop a call): the window comes back down with it.
        let mut s = Stops::new(vec!["NOW".into()]);
        assert_eq!(s.hit("the STOP NOW"), Some(8));
        s.hit("the"); // the text grew shorter; nothing new is written yet
        assert_eq!(s.hit("the NOW"), Some(4));
    }
}