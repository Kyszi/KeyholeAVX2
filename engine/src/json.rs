//! JSON (RFC 8259): a parser and a writer of our own, for the server's requests and answers and for tool
//! declarations, which are JSON schemas, and calls, whose arguments are JSON.

/// A JSON value. Objects keep their keys in the order written; numbers keep the text they were written as.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

/// How deep arrays and objects may nest: deeper would only come from a client that means harm, and
/// the parser, which recurses, would run out of stack.
const DEPTH: usize = 200;

/// The keys an object may have before the parser keeps where each one stands, in place of looking along them
/// for every key it reads (`Parser::object`).
const FEW_KEYS: usize = 16;

impl Json {
    pub fn parse(text: &str) -> Result<Json, String> {
        Json::parse_within(text, usize::MAX).map_err(|e| e.expect("no bound on the values"))
    }

    /// `parse`, for text that may hold `most` values at most (each string, number, list, object, true, false and null
    /// counts one, and a key does not): a text with more is refused at the first value past the bound, before the
    /// parser holds the rest, with Err(None). A value takes some 50 bytes once parsed, beside a string's text, so a
    /// list of zeros takes 25 times its text: the server bounds what a request's body may hold (server/request.rs).
    pub fn parse_within(text: &str, most: usize) -> Result<Json, Option<String>> {
        let mut p = Parser { s: text.as_bytes(), at: 0, depth: 0, values: most, over: false };
        let v = p.value().map_err(|e| (!p.over).then_some(e))?;
        p.space();
        if p.at < p.s.len() {
            return Err(Some(p.error("text after the value")));
        }
        Ok(v)
    }

    /// The member `key` of an object (the last, if written twice); None for anything else.
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(members) => members.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn str(&self) -> Option<&str> {
        match self {
            Json::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn number(&self) -> Option<f64> {
        match self {
            Json::Number(n) => n.parse().ok(),
            _ => None,
        }
    }

    /// True as Jinja and Python have it: null, false, 0, "", [] and {} are false.
    pub fn truthy(&self) -> bool {
        match self {
            Json::Null => false,
            Json::Bool(b) => *b,
            Json::Number(_) => self.number() != Some(0.0),
            Json::String(s) => !s.is_empty(),
            Json::Array(v) => !v.is_empty(),
            Json::Object(v) => !v.is_empty(),
        }
    }

    /// The text of a string, and of anything else its JSON.
    pub fn text(&self) -> String {
        self.str().map_or_else(|| self.to_string(), str::to_string)
    }

    /// As Python's `json.dumps` writes what `json.loads` read from this value's text: ", " and ": "
    /// between items, numbers as Python writes them. That is the chat template's `tojson` filter.
    pub fn spaced(&self) -> String {
        let mut out = String::new();
        self.write(&mut out, true);
        out
    }

    fn write(&self, out: &mut String, spaced: bool) {
        let (comma, colon) = if spaced { (", ", ": ") } else { (",", ":") };
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Number(n) if spaced => out.push_str(&python_number(n)),
            Json::Number(n) => out.push_str(n),
            Json::String(s) => quote(s, out),
            Json::Array(items) => {
                out.push('[');
                for (i, v) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(comma);
                    }
                    v.write(out, spaced);
                }
                out.push(']');
            }
            Json::Object(members) => {
                out.push('{');
                for (i, (k, v)) in members.iter().enumerate() {
                    if i > 0 {
                        out.push_str(comma);
                    }
                    quote(k, out);
                    out.push_str(colon);
                    v.write(out, spaced);
                }
                out.push('}');
            }
        }
    }
}

/// Compact: no spaces at all.
impl std::fmt::Display for Json {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let mut out = String::new();
        self.write(&mut out, false);
        f.write_str(&out)
    }
}

impl From<&str> for Json {
    fn from(s: &str) -> Json {
        Json::String(s.to_string())
    }
}

impl From<String> for Json {
    fn from(s: String) -> Json {
        Json::String(s)
    }
}

impl From<usize> for Json {
    fn from(n: usize) -> Json {
        Json::Number(n.to_string())
    }
}

/// An object from its members, for writing answers.
pub fn object<const N: usize>(members: [(&str, Json); N]) -> Json {
    Json::Object(members.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

/// A JSON number as Python writes the value it reads from it: an integer as it is, anything with a
/// point or an exponent as the shortest decimal that reads back as the same double (1e3 is 1000.0,
/// 1e-7 is 1e-07), in fixed notation while the point falls within 16 digits of the first.
fn python_number(text: &str) -> String {
    if !text.contains(['.', 'e', 'E']) {
        return text.parse::<i64>().map_or_else(|_| text.to_string(), |n| n.to_string()); // -0 is 0
    }
    let x: f64 = text.parse().unwrap(); // the parser let only valid numbers through
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    // Rust's {:e} gives the shortest digits too, as d.ddde-N.
    let shortest = format!("{x:e}");
    let (mantissa, exp) = shortest.split_once('e').unwrap();
    let (sign, mantissa) = mantissa.strip_prefix('-').map_or(("", mantissa), |m| ("-", m));
    let digits = mantissa.replace('.', "");
    let exp: i32 = exp.parse().unwrap();
    let point = exp + 1; // the point comes after this many digits
    if point <= -4 || point > 16 {
        let rest = if digits.len() > 1 { format!(".{}", &digits[1..]) } else { String::new() };
        format!("{sign}{}{rest}e{}{:02}", &digits[..1], if exp < 0 { '-' } else { '+' }, exp.abs())
    } else if point <= 0 {
        format!("{sign}0.{}{digits}", "0".repeat(-point as usize))
    } else if point as usize >= digits.len() {
        format!("{sign}{digits}{}.0", "0".repeat(point as usize - digits.len()))
    } else {
        format!("{sign}{}.{}", &digits[..point as usize], &digits[point as usize..])
    }
}

/// `s` as a JSON string, escaped as Python's `json.dumps(ensure_ascii=False)` escapes it: quotes,
/// backslashes and control characters; everything else as it is.
pub fn quote(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    s: &'a [u8],
    at: usize,
    depth: usize,
    values: usize, // how many more values the text may hold (`Json::parse_within`)
    over: bool,    // it held more
}

impl Parser<'_> {
    fn error(&self, what: &str) -> String {
        format!("{what} at byte {}", self.at)
    }

    fn space(&mut self) {
        while matches!(self.s.get(self.at), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    fn eat(&mut self, c: u8) -> bool {
        self.space();
        let found = self.s.get(self.at) == Some(&c);
        self.at += found as usize;
        found
    }

    fn value(&mut self) -> Result<Json, String> {
        self.space();
        if self.values == 0 {
            self.over = true;
            return Err(self.error("more values than the text may hold"));
        }
        self.values -= 1;
        let Some(&c) = self.s.get(self.at) else { return Err(self.error("the text ends where a value should be")) };
        match c {
            b'{' | b'[' => {
                self.depth += 1;
                if self.depth > DEPTH {
                    return Err(self.error(&format!("arrays and objects nested deeper than {DEPTH}")));
                }
                self.at += 1;
                let v = if c == b'{' { self.object() } else { self.array() };
                self.depth -= 1;
                v
            }
            b'"' => Ok(Json::String(self.string()?)),
            b't' => self.word("true", Json::Bool(true)),
            b'f' => self.word("false", Json::Bool(false)),
            b'n' => self.word("null", Json::Null),
            b'-' | b'0'..=b'9' => self.number(),
            _ => Err(self.error("not a JSON value")),
        }
    }

    fn word(&mut self, word: &str, v: Json) -> Result<Json, String> {
        if !self.s[self.at..].starts_with(word.as_bytes()) {
            return Err(self.error("not a JSON value"));
        }
        self.at += word.len();
        Ok(v)
    }

    fn object(&mut self) -> Result<Json, String> {
        let mut members: Vec<(String, Json)> = vec![];
        // Where each key stands among the members, once there are FEW_KEYS: looking along them for every key took
        // time as the square of their count, minutes for a body of a million keys.
        let mut places: std::collections::HashMap<String, usize> = Default::default();
        if self.eat(b'}') {
            return Ok(Json::Object(members));
        }
        loop {
            self.space();
            if self.s.get(self.at) != Some(&b'"') {
                return Err(self.error("expected a key in quotes"));
            }
            let key = self.string()?;
            if !self.eat(b':') {
                return Err(self.error("expected ':' after a key"));
            }
            let v = self.value()?;
            // A key written twice keeps its first place and its last value, as in Python.
            let at = if members.len() < FEW_KEYS {
                members.iter().position(|(k, _)| *k == key)
            } else {
                if places.is_empty() {
                    places = members.iter().enumerate().map(|(at, (k, _))| (k.clone(), at)).collect();
                }
                places.get(&key).copied()
            };
            match at {
                Some(at) => members[at].1 = v,
                None => {
                    if !places.is_empty() {
                        places.insert(key.clone(), members.len());
                    }
                    members.push((key, v));
                }
            }
            if self.eat(b'}') {
                return Ok(Json::Object(members));
            }
            if !self.eat(b',') {
                return Err(self.error("expected ',' or '}' in an object"));
            }
        }
    }

    fn array(&mut self) -> Result<Json, String> {
        let mut items = vec![];
        if self.eat(b']') {
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.value()?);
            if self.eat(b']') {
                return Ok(Json::Array(items));
            }
            if !self.eat(b',') {
                return Err(self.error("expected ',' or ']' in an array"));
            }
        }
    }

    fn digits(&mut self) -> usize {
        let start = self.at;
        while matches!(self.s.get(self.at), Some(b'0'..=b'9')) {
            self.at += 1;
        }
        self.at - start
    }

    /// -?(0|[1-9][0-9]*)(.[0-9]+)?([eE][+-]?[0-9]+)?
    fn number(&mut self) -> Result<Json, String> {
        let start = self.at;
        self.at += (self.s[self.at] == b'-') as usize;
        let first = self.at;
        if self.digits() == 0 || (self.s[first] == b'0' && self.at - first > 1) {
            return Err(self.error("not a JSON number"));
        }
        if self.s.get(self.at) == Some(&b'.') {
            self.at += 1;
            if self.digits() == 0 {
                return Err(self.error("no digits after a decimal point"));
            }
        }
        if matches!(self.s.get(self.at), Some(b'e' | b'E')) {
            self.at += 1;
            self.at += matches!(self.s.get(self.at), Some(b'+' | b'-')) as usize;
            if self.digits() == 0 {
                return Err(self.error("no digits in an exponent"));
            }
        }
        Ok(Json::Number(String::from_utf8(self.s[start..self.at].to_vec()).unwrap()))
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let digits = self.s.get(self.at..self.at + 4).and_then(|h| std::str::from_utf8(h).ok()).filter(|h| h.bytes().all(|b| b.is_ascii_hexdigit()));
        let v = digits.map(|h| u32::from_str_radix(h, 16).unwrap()).ok_or_else(|| self.error("expected four hex digits after \\u"))?;
        self.at += 4;
        Ok(v)
    }

    /// The string that starts at the quote under `at`. The text is UTF-8 already (it is a `str`), so
    /// runs between escapes are copied whole.
    fn string(&mut self) -> Result<String, String> {
        self.at += 1;
        let mut out = String::new();
        let mut run = self.at;
        loop {
            if words() {
                self.at = plain(self.s, self.at);
            }
            let Some(&c) = self.s.get(self.at) else { return Err(self.error("a string is not closed")) };
            match c {
                b'"' | b'\\' => {
                    out.push_str(std::str::from_utf8(&self.s[run..self.at]).unwrap());
                    self.at += 1;
                    if c == b'"' {
                        return Ok(out);
                    }
                    let Some(&e) = self.s.get(self.at) else { return Err(self.error("a string is not closed")) };
                    self.at += 1;
                    match e {
                        b'"' | b'\\' | b'/' => out.push(e as char),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let mut code = self.hex4()?;
                            // A pair of surrogates is one character; one alone is none, and becomes U+FFFD.
                            if (0xD800..0xDC00).contains(&code) && self.s[self.at..].starts_with(b"\\u") {
                                let back = self.at;
                                self.at += 2;
                                let low = self.hex4()?;
                                if (0xDC00..0xE000).contains(&low) {
                                    code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                                } else {
                                    self.at = back;
                                }
                            }
                            out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                        }
                        _ => {
                            self.at -= 1;
                            return Err(self.error("not a JSON escape"));
                        }
                    }
                    run = self.at;
                }
                0..=0x1f => return Err(self.error("a control character in a string must be escaped")),
                _ => self.at += 1,
            }
        }
    }
}

/// Whether a string's text is passed over eight bytes at a time (`plain`): yes unless
/// KEYHOLE_JSON_WORDS is 0 (a byte at a time, as before).
fn words() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("KEYHOLE_JSON_WORDS").map_or(true, |v| v != "0"))
}

/// The first byte of `s` from `at` on that a string's text does not take as it is (a quote, a
/// backslash, a control character), or where `s` ends: eight bytes at a time, as a request's
/// pictures are megabytes of base64 in one string (`kbench pictures 9`: a body of 4.33 MB parsed in
/// 1.65 ms, 4.51 a byte at a time; a megabyte of text in 1.5 for 1.6). Each word's test is exact: a byte is zero where
/// the word less one in each byte borrows into a byte whose top bit was clear (no byte at or above
/// 0x80 is any of these).
fn plain(s: &[u8], mut at: usize) -> usize {
    const ONES: u64 = 0x0101_0101_0101_0101;
    const TOPS: u64 = 0x8080_8080_8080_8080;
    let below = |w: u64, n: u64| w.wrapping_sub(ONES * n) & !w & TOPS; // some byte below n (n at most 0x80)
    while let Some(word) = s.get(at..at + 8) {
        let w = u64::from_le_bytes(word.try_into().expect("eight bytes"));
        if below(w ^ (ONES * b'"' as u64), 1) | below(w ^ (ONES * b'\\' as u64), 1) | below(w, 0x20) != 0 {
            break;
        }
        at += 8;
    }
    at
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_stops_where_the_bytes_do() {
        // Every special byte at every place of a long run, among bytes on both sides of each test's edges.
        let fill: Vec<u8> = (0..40).map(|i| [b'A', b'z', b'!', b'#', 0x7f, 0xc3, 0xa9, b'[', b']', b' '][i % 10]).collect();
        for special in [b'"', b'\\', 0u8, 0x1f, b'\n'] {
            for place in 0..fill.len() {
                let mut s = fill.clone();
                s[place] = special;
                let stop = plain(&s, 0);
                assert!(stop <= place && s[stop..place].iter().all(|&c| c >= 0x20 && c != b'"' && c != b'\\'), "{special} at {place}: stopped at {stop}");
            }
        }
        assert_eq!(plain(&fill, 3), fill.len() - (fill.len() - 3) % 8);
        let long = format!("\"{}\"", "QUJD+/9z".repeat(1000));
        assert_eq!(Json::parse(&long).unwrap().str().map(str::len), Some(8000));
        assert!(Json::parse(&format!("\"{}\u{1}\"", "a".repeat(20))).is_err());
    }

    /// A text with more values than its bound is refused at the first value past it, as such (Err(None)), and a text
    /// with as many is read; a key is no value, and any other error is said as before, at the bound too.
    #[test]
    fn a_text_of_more_values_than_its_bound_is_refused_as_such() {
        let zeros = |n: usize| format!("[{}]", vec!["0"; n].join(","));
        assert_eq!(Json::parse_within(&zeros(9), 10).map(|v| v.to_string()), Ok(zeros(9))); // the list and nine zeros
        assert_eq!(Json::parse_within(&zeros(10), 10), Err(None));
        assert_eq!(Json::parse_within(r#"{"a": 1, "b": [true, null]}"#, 5).map(|v| v.to_string()), Ok(r#"{"a":1,"b":[true,null]}"#.into()));
        assert_eq!(Json::parse_within(r#"{"a": 1, "b": [true, null]}"#, 4), Err(None));
        assert!(matches!(Json::parse_within("[0,0,0", 4), Err(Some(e)) if e.contains("expected ',' or ']'")));
        assert!(matches!(Json::parse_within("[0,0,0] x", 4), Err(Some(e)) if e.contains("text after the value")));
        let t = std::time::Instant::now();
        assert_eq!(Json::parse_within(&zeros(4 << 20), 1 << 20), Err(None));
        assert!(t.elapsed() < std::time::Duration::from_secs(5), "{:?}", t.elapsed());
    }

    fn round(text: &str) -> String {
        Json::parse(text).unwrap().to_string()
    }

    #[test]
    fn values() {
        assert_eq!(round(" { \"a\" : [1, -2.5e+3, 0, 0.25, true, false, null, {}, []], \"b\": \"x\" } "), r#"{"a":[1,-2.5e+3,0,0.25,true,false,null,{},[]],"b":"x"}"#);
        assert_eq!(Json::parse("[1,{\"k\":[2]}]").unwrap().spaced(), r#"[1, {"k": [2]}]"#);
        assert_eq!(Json::parse("{\"z\":1,\"a\":2,\"z\":3}").unwrap(), Json::Object(vec![("z".into(), Json::Number("3".into())), ("a".into(), Json::Number("2".into()))]));
        let v = Json::parse(r#"{"n": 1.5, "s": "t", "o": {"x": null}}"#).unwrap();
        assert_eq!((v.get("n").unwrap().number(), v.get("s").unwrap().str(), v.get("o").unwrap().get("x")), (Some(1.5), Some("t"), Some(&Json::Null)));
        assert!(v.get("missing").is_none() && Json::Null.get("x").is_none());
        let truth: Vec<bool> = ["null", "false", "0", "0.0", "\"\"", "[]", "{}", "true", "2", "\"a\"", "[0]", "{\"a\":0}"].iter().map(|t| Json::parse(t).unwrap().truthy()).collect();
        assert_eq!(truth, [false, false, false, false, false, false, false, true, true, true, true, true]);
    }

    #[test]
    fn numbers_as_python_writes_them() {
        // What `json.dumps(json.loads(t))` printed for each, with Python 3.12.
        let python = "1e3 1000.0|0.001 0.001|-2.5 -2.5|1e-7 1e-07|1e16 1e+16|1e15 1000000000000000.0|0.0001 0.0001|0.00001 1e-05|0.0 0.0|-0.0 -0.0|123.456 123.456|1.5e300 1.5e+300|12345678901234567890 12345678901234567890|-0 0|1E2 100.0|2.50 2.5|1e999 Infinity|-1e999 -Infinity|1.23e-5 1.23e-05|5e-324 5e-324|1.7976931348623157e308 1.7976931348623157e+308|0.1 0.1|100 100|-17 -17";
        for pair in python.split('|') {
            let (text, want) = pair.split_once(' ').unwrap();
            assert_eq!(Json::parse(text).unwrap().spaced(), want, "{text}");
            assert_eq!(Json::parse(text).unwrap().to_string(), text);
        }
    }

    #[test]
    fn strings() {
        let s = Json::parse(r#""q\"b\\s\/ \b\f\n\r\t \u00e9 \ud83d\ude00 \u0001 \ud800x \udc00 ä😀""#).unwrap();
        assert_eq!(s.str().unwrap(), "q\"b\\s/ \u{8}\u{c}\n\r\t é 😀 \u{1} \u{fffd}x \u{fffd} ä😀");
        // Written back as Python writes it: short escapes where there are, \u00XX for the other control characters.
        assert_eq!(s.to_string(), r#""q\"b\\s/ \b\f\n\r\t é 😀 \u0001 �x � ä😀""#);
        assert_eq!(Json::parse(&s.to_string()).unwrap(), s);
        assert_eq!(Json::from("\u{7f}\u{1f}").to_string(), "\"\u{7f}\\u001f\"");
    }

    #[test]
    fn errors() {
        for bad in ["", "{", "[1,]", "{\"a\":1,}", "{a:1}", "[1 2]", "01", "-", "1.", ".5", "1e", "+1", "tru", "nul", "\"abc", "\"\\x\"", "\"\\u12\"", "\"a\nb\"", "[1] 2", "{\"a\" 1}", "NaN"] {
            assert!(Json::parse(bad).is_err(), "{bad:?} parsed");
        }
        assert!(Json::parse(&"[".repeat(DEPTH)).unwrap_err().contains("text ends"));
        assert!(Json::parse(&"[".repeat(DEPTH + 1)).unwrap_err().contains("nested deeper"));
        assert_eq!(Json::parse(&format!("{}{}", "[".repeat(DEPTH), "]".repeat(DEPTH))).unwrap().to_string().len(), 2 * DEPTH);
    }

    /// An object's keys are found in time as their count, not its square: 100,000 keys took some seconds, a million
    /// minutes. A key written twice keeps its first place and its last value, in a small object and a large one.
    #[test]
    fn many_keys() {
        for n in [3, FEW_KEYS - 1, FEW_KEYS, FEW_KEYS + 1, 100] {
            let text = format!("{{{},\"k1\":\"again\",\"k0\":\"last\"}}", (0..n).map(|k| format!("\"k{k}\":{k}")).collect::<Vec<_>>().join(","));
            let Json::Object(members) = Json::parse(&text).unwrap() else { panic!() };
            assert_eq!(members.len(), n, "{n}");
            assert_eq!((&members[0], &members[1]), (&("k0".into(), "last".into()), &("k1".into(), "again".into())), "{n}");
            assert!(members[2..].iter().enumerate().all(|(k, (key, v))| *key == format!("k{}", k + 2) && v.number() == Some((k + 2) as f64)), "{n}");
        }
        let text = format!("{{{}}}", (0..100_000).map(|k| format!("\"a{k}\":0")).collect::<Vec<_>>().join(","));
        let t = std::time::Instant::now();
        let Json::Object(members) = Json::parse(&text).unwrap() else { panic!() };
        assert!(members.len() == 100_000 && t.elapsed().as_secs_f64() < 2.0, "{:?}", t.elapsed());
    }

    #[test]
    fn megabytes() {
        // A body of several megabytes: a long conversation as a coding agent sends it.
        let text = "line of code with \"quotes\", a tab\t and ünïcödé\n".repeat(20_000);
        let body = format!(r#"{{"messages": [{}]}}"#, (0..8).map(|i| format!(r#"{{"role": "user", "content": {}, "n": {i}}}"#, Json::from(text.as_str()))).collect::<Vec<_>>().join(", "));
        assert!(body.len() > 7_000_000);
        let v = Json::parse(&body).unwrap();
        let Some(Json::Array(messages)) = v.get("messages") else { panic!() };
        assert_eq!(messages.len(), 8);
        assert_eq!(messages[7].get("content").unwrap().str().unwrap(), text);
        assert_eq!(Json::parse(&v.to_string()).unwrap(), v);
    }
}
