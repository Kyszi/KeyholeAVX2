//! The commands' flags: a flag's value read and checked, or an error that names the flag and says what it takes. The
//! commands that load a model read every flag of theirs this way before the load (cli/chat.rs `Loading`, cli/serve.rs
//! `Serving`), so that a wrong one ends the start in a moment and not after the model has loaded.

use std::io;

fn wrong(what: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, what)
}

/// The text after flag `name`, or None where the flag is not given. Where nothing follows it (the arguments end, the
/// next is another flag, or it is empty), an error that says `name` needs `what` (a file, a word) after it.
pub fn word<'a>(args: &'a [String], name: &str, what: &str) -> io::Result<Option<&'a str>> {
    match args.iter().position(|a| a == name) {
        None => Ok(None),
        Some(i) => args.get(i + 1).filter(|v| !v.is_empty() && !v.starts_with("--")).map(|v| Some(v.as_str())).ok_or_else(|| wrong(format!("{name} needs {what} after it"))),
    }
}

/// A flag's number, or `default` where the flag is not given; a flag without a number after it, or with another word
/// there, is an error that names it.
pub fn flag(args: &[String], name: &str, default: f64) -> io::Result<f64> {
    match word(args, name, "a number").map_err(|_| wrong(format!("{name} needs a number after it")))? {
        None => Ok(default),
        Some(v) => v.parse::<f64>().ok().filter(|v| !v.is_nan()).ok_or_else(|| wrong(format!("{name} is {v}: it takes a number"))),
    }
}

/// A flag's count, or `default` where the flag is not given: a whole number from `least` to `most`, or an error that names
/// the flag (`--port 70000`, `--ctx 0`, `--picture-tokens x`).
pub fn count(args: &[String], name: &str, default: usize, least: usize, most: usize) -> io::Result<usize> {
    let range = match most {
        usize::MAX => format!("of {least} or more"),
        _ => format!("from {least} to {most}"),
    };
    match word(args, name, "a number").map_err(|_| wrong(format!("{name} needs a number after it")))? {
        None => Ok(default),
        Some(v) => match v.parse::<f64>() {
            Ok(n) if n.fract() == 0.0 && n >= least as f64 && n <= most as f64 => Ok(n as usize),
            _ => Err(wrong(format!("{name} is {v}: it takes a whole number {range}"))),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(line: &str) -> Vec<String> {
        line.split(' ').map(String::from).collect()
    }

    #[test]
    fn a_flag_out_of_its_range_or_without_its_number_is_named() {
        assert_eq!(count(&args("serve m w --port 8081 --ctx 32768"), "--port", 8080, 1, 65535).unwrap(), 8081);
        assert_eq!(count(&args("serve m w"), "--ctx", 4096, 1, 1 << 32).unwrap(), 4096);
        for (line, name, said) in [
            ("serve m w --port 70000", "--port", "--port is 70000: it takes a whole number from 1 to 65535"),
            ("serve m w --ctx 0", "--ctx", "--ctx is 0: it takes a whole number from 1"),
            ("serve m w --ctx 1.5", "--ctx", "--ctx is 1.5"),
            ("serve m w --ctx", "--ctx", "--ctx needs a number after it"),
            ("serve m w --ctx --port", "--ctx", "--ctx needs a number after it"),
            ("serve m w --picture-tokens x", "--picture-tokens", "--picture-tokens is x: it takes a whole number from 1 to 65535"),
        ] {
            let e = count(&args(line), name, 1, 1, 65535).unwrap_err().to_string();
            assert!(e.starts_with(said), "{line}: {e}");
        }
        assert_eq!(count(&args("serve m w --batch x"), "--batch", 1, 0, usize::MAX).unwrap_err().to_string(), "--batch is x: it takes a whole number of 0 or more");
        assert_eq!(flag(&args("chat m w --ram-gb 12.5"), "--ram-gb", 20.0).unwrap(), 12.5);
        assert!(flag(&args("chat m w --ram-gb"), "--ram-gb", 20.0).is_err());
        assert_eq!(flag(&args("chat m w --temperature hot"), "--temperature", 1.0).unwrap_err().to_string(), "--temperature is hot: it takes a number");
    }

    #[test]
    fn a_flag_s_word_is_there_or_said_to_be_missing() {
        assert_eq!(word(&args("serve m w --vision v.gguf"), "--vision", "a file").unwrap(), Some("v.gguf"));
        assert_eq!(word(&args("serve m w"), "--vision", "a file").unwrap(), None);
        for line in ["serve m w --vision", "serve m w --vision --ctx 4096"] {
            assert_eq!(word(&args(line), "--vision", "a file").unwrap_err().to_string(), "--vision needs a file after it", "{line}");
        }
    }
}
