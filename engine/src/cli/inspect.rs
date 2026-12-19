//! `inspect`: what a start of a model would find, from its files' headers alone, before anything loads (no GPU, no
//! RAM locked): whether the engine runs it, its packings, its n-gram table, the tensors the load would repack in Q8_0
//! (qwen4/fit.rs) and whether it holds every setting and tensor the load reads (qwen4/shape.rs), its tokenizer and the
//! chat format's special tokens, the drafting head the flags choose (qwen4/mtp.rs), the kernel shapes this PC's card
//! would take (crate::tune: its adapter is listed, not opened), the vision file, a warm-up trace
//! given with --warm, and the values of serve's flags given after the model. The app's "Use own model" asks it of a
//! file before a start (app/app.mjs, `inspect`), so that a file the engine would stop at is said there.

use super::chat::Loading;
use super::flags::{count, flag, word};
use super::serve::{vision_fits, Serving};
use keyhole_engine::gguf;
use keyhole_engine::json::{object, Json};
use keyhole_engine::qwen4::shape::{self, Shape};
use keyhole_engine::qwen4::{fit, mtp};
use keyhole_engine::sources;
use keyhole_engine::tiers::Trace;
use std::collections::BTreeMap;
use std::io;
use std::path::Path;

/// `engine inspect MODEL [--ple FILE] [--mtp ...|--head FILE|--no-mtp] [--vision MMPROJ] [--warm WARM.bin] [serve's
/// flags] [--json]`; status 1 where a start would stop.
pub fn inspect(model: &Path, args: &[String]) -> io::Result<()> {
    let report = report(model, args);
    let ok = report.get("ok") == Some(&Json::Bool(true));
    match args.iter().any(|a| a == "--json") {
        true => println!("{report}"),
        false => print!("{}", plainly(&report)),
    }
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}

/// The report, as JSON: `ok`, `errors` (what stops a start) and `warnings` (what a start goes on without), and a part
/// for each file.
pub fn report(model: &Path, args: &[String]) -> Json {
    let (mut errors, mut warnings): (Vec<String>, Vec<String>) = (vec![], vec![]);
    let text = |s: &str| Json::from(s);
    let name = |p: &Path| p.display().to_string();
    let mut parts: Vec<(&str, Json)> = vec![("file", text(&name(model))), ("name", text(&sources::display_name(model)))];
    let mut g = match sources::read_model(model) {
        Ok(g) => g,
        Err(e) => {
            errors.push(e.to_string());
            return finish(parts, errors, warnings);
        }
    };
    let arch = g.strings.get("general.architecture").cloned().unwrap_or_default();
    parts.push(("architecture", text(&arch)));
    parts.push(("general_name", g.strings.get("general.name").map_or(Json::Null, |n| text(n))));
    let mut types: BTreeMap<String, usize> = BTreeMap::new();
    g.tensors.values().for_each(|t| *types.entry(gguf::type_name(t.typ)).or_default() += 1);
    parts.push(("types", Json::Object(types.into_iter().map(|(k, n)| (k, n.into())).collect())));
    let bytes: usize = g.tensors.values().map(|t| t.bytes()).sum();
    parts.push(("gb", Json::Number(format!("{:.2}", bytes as f64 / 1e9))));
    if arch != "qwen4exp" {
        errors.push(keyhole_engine::server::not_served(g.strings.get("general.architecture").map(String::as_str)));
        return finish(parts, errors, warnings);
    }
    // Its shape, and the model of the catalog it is (a fine-tune's file is of its base model's shape): what the app
    // takes the warm-up trace and the launch's defaults by.
    let int = |key: &str| g.ints.get(&format!("qwen4exp.{key}")).copied().unwrap_or(0) as usize;
    let d = g.tensors.get("token_embd.weight").map_or(0, |t| t.dims[0] as usize);
    let (layers, experts, used) = (int("block_count").saturating_sub(int("nextn_predict_layers")), int("expert_count"), int("expert_used_count"));
    parts.push(("shape", object([("width", d.into()), ("layers", layers.into()), ("experts", experts.into()), ("used", used.into())])));
    let family = match (d, layers, experts, used) {
        (2048, 40, 256, 8) => Json::from("Qwen4-35B-A3B"),
        (2560, _, _, _) => Json::from("Qwen3.8-Flash-Next"),
        _ => Json::Null,
    };
    parts.push(("family", family));
    if let Err(e) = g.readable() {
        errors.push(e.to_string());
    }
    // The tokenizer, and the special tokens the chat format writes and reads (a picture's too, with --vision).
    let named = |e: String| format!("{}: {e}", model.display());
    let vision_file = args.iter().position(|a| a == "--vision" || a == "--mmproj").map(|i| args.get(i + 1).map(String::as_str).unwrap_or(""));
    if let Err(e) = keyhole_engine::tokenizer::check(&g) {
        errors.push(named(e));
    }
    if let Err(e) = keyhole_engine::server::Format::of(&g).and_then(|format| format.check(&g, vision_file.is_some())) {
        errors.push(named(e));
    }
    // The n-gram table: in the model's file, from --ple, or missing.
    let table = g.tensors.get(sources::PLE).map(|t| (t.file.display().to_string(), gguf::type_name(t.typ)));
    let ple = match (sources::needs_table(&g), table, sources::ple()) {
        (false, _, _) => object([("status", "not needed".into())]),
        (true, Some((file, typ)), Some(_)) => object([("status", "from --ple".into()), ("file", file.as_str().into()), ("type", typ.as_str().into())]),
        (true, Some((file, typ)), None) => object([("status", "in the model's file".into()), ("file", file.as_str().into()), ("type", typ.as_str().into())]),
        (true, None, _) => {
            errors.push(sources::require_table(&g, model).err().map_or_else(String::new, |e| e.to_string()));
            object([("status", "missing".into())])
        }
    };
    parts.push(("ple", ple));
    // The packings the load would repack.
    match fit::fit(&mut g, layers) {
        Ok(fitted) => {
            let groups = fitted.groups.iter().map(|(what, n, had)| object([("tensors", what.as_str().into()), ("count", (*n).into()), ("from", Json::Array(had.iter().map(|h| h.as_str().into()).collect()))])).collect();
            parts.push(("repacked_q8_0", Json::Array(groups)));
            if fitted.tensors() > 0 {
                warnings.push(fit::said(&fitted).unwrap_or_default().trim().to_string());
            }
            // Every setting and tensor the load reads, in the packings it reads them in once repacked (with the table
            // there: one that is missing is said above).
            if g.tensors.contains_key(sources::PLE) {
                if let Err(e) = shape::check(&g, model) {
                    errors.push(e.to_string());
                }
            }
        }
        Err(e) => errors.push(e.to_string()),
    }
    // The drafting head.
    let head = match mtp::resolve(args, model, &g) {
        Ok(r) => {
            let refused: Vec<Json> = r.refused.iter().map(|(p, why)| object([("file", name(p).as_str().into()), ("why", why.as_str().into())])).collect();
            let chosen = r.file.as_ref().map_or(Json::Null, |(p, _)| name(p).as_str().into());
            let typ = r.file.as_ref().map_or(Json::Null, |(_, t)| t.as_str().into());
            match (&r.mode, &r.file) {
                (Some(mtp::Mode::Strict(_)), None) => errors.push(format!("--head: {}", r.refused.first().map_or(String::new(), |(p, why)| format!("{}: {why}", p.display())))),
                (Some(mtp::Mode::Default | mtp::Mode::Custom(_)), None) => warnings.push("no drafting head fits this model: it writes without one".into()),
                _ => {}
            }
            if let (true, Some((p, _))) = (r.earlier, &r.file) {
                warnings.push(mtp::earlier_note(p));
            }
            let own = r.file.as_ref().is_some_and(|(p, _)| p == model);
            object([("mode", r.mode.as_ref().map_or("none", |m| m.word()).into()), ("file", chosen), ("type", typ), ("own_layer", Json::Bool(own)), ("refused", Json::Array(refused))])
        }
        Err(e) => {
            errors.push(e.to_string());
            Json::Null
        }
    };
    parts.push(("mtp", head));
    // The kernel shapes a load of it on this PC's card would take (keyhole_engine::tune, the load's own rules), from the
    // tune file and the switches, the card not opened: its state, and as a warning the line the load would say; the tune
    // file's entry of this card and model that the rule found (as the file holds it: its date, driver, verdict and
    // shapes), for the app's account of it; and whether a tune covers the file at all (Flash-Next's files and those whose
    // experts are in another packing take the engine's own shapes).
    let covers = keyhole_engine::tune::untunable(&g, &keyhole_engine::tune::kinds_of(&g)).is_none();
    match keyhole_engine::tune::inspected(&g) {
        Some(Ok(chosen)) => {
            parts.push(("tune", chosen.state.word().into()));
            parts.push(("tune_entry", chosen.entry.as_ref().map_or(Json::Null, |e| e.to_json())));
            warnings.extend(chosen.note);
        }
        Some(Err(e)) => {
            parts.push(("tune", Json::Null));
            parts.push(("tune_entry", Json::Null));
            errors.push(e);
        }
        None => {
            parts.push(("tune", Json::Null));
            parts.push(("tune_entry", Json::Null));
        }
    }
    parts.push(("tune_covers", Json::Bool(covers)));
    // The vision file: its header against the model's (serve.rs `vision_fits`).
    if let Some(file) = vision_file {
        let file = if file.starts_with("--") { "" } else { file };
        let fits = match file.is_empty() {
            true => Err(io::Error::new(io::ErrorKind::InvalidInput, "--vision needs a file (the model's vision part, mmproj-*.gguf) after it")),
            false => vision_fits(Path::new(file), model, &g),
        };
        if let Err(e) = &fits {
            errors.push(e.to_string());
        }
        parts.push(("vision", object([("file", file.into()), ("fits", Json::Bool(fits.is_ok()))])));
    }
    // A warm-up trace, with --warm: whether it is this model's.
    match word(args, "--warm", "a file (a warm-up trace, engine/fixtures/*-warm-*.bin)") {
        Ok(None) => {}
        Ok(Some(file)) => {
            let fits = Trace::read(Path::new(file)).and_then(|trace| match Shape::of(&g) {
                Some(shape) => shape.takes(&trace).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, format!("{file}: {e}"))),
                None => Ok(()), // a file without the shape's settings is refused above
            });
            if let Err(e) = &fits {
                errors.push(e.to_string());
            }
            parts.push(("warm", object([("file", file.into()), ("fits", Json::Bool(fits.is_ok()))])));
        }
        Err(e) => errors.push(e.to_string()),
    }
    // serve's flags given after the model: each value as a start reads it (main.rs, serve.rs `Serving`, chat.rs `Loading`).
    for e in flags(args) {
        errors.push(e.to_string());
    }
    finish(parts, errors, warnings)
}

/// What a start of `serve` with these flags would refuse of their values, each flag's error: the numbers main.rs reads,
/// serve's own (`Serving`) and the load's (`Loading`; the head's file is said by `mtp` above).
fn flags(args: &[String]) -> Vec<io::Error> {
    let numbers = [count(args, "--port", 8080, 1, u16::MAX as usize).err(), count(args, "--ctx", 4096, 1, u32::MAX as usize).err(), flag(args, "--vram-gb", 0.0).err(), flag(args, "--ram-gb", 0.0).err()];
    let own = [Serving::read(args).err(), Loading::flags(args).err()];
    numbers.into_iter().chain(own).flatten().collect()
}

fn finish(mut parts: Vec<(&str, Json)>, errors: Vec<String>, warnings: Vec<String>) -> Json {
    // Each said once: a flag's value can be found wrong by two checks (--vision's, by the vision part's and by serve's flags).
    let list = |v: Vec<String>| {
        let mut said: Vec<String> = vec![];
        v.into_iter().filter(|s| !s.is_empty()).for_each(|s| if !said.contains(&s) { said.push(s) });
        Json::Array(said.into_iter().map(Json::from).collect())
    };
    let ok = errors.iter().all(String::is_empty);
    parts.insert(0, ("ok", Json::Bool(ok)));
    parts.push(("errors", list(errors)));
    parts.push(("warnings", list(warnings)));
    Json::Object(parts.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

/// The report as lines for a terminal.
fn plainly(r: &Json) -> String {
    let mut out = String::new();
    let field = |k: &str| r.get(k).map(Json::text).unwrap_or_default();
    // A file whose header could not be read has no architecture, size or packings to say: its errors say why.
    let about = match (r.get("architecture"), r.get("gb")) {
        (Some(arch), Some(gb)) => format!(" ({}, {} GB)", arch.text(), gb.text()),
        _ => String::new(),
    };
    out += &format!("{}: {}{about}\n", field("name"), if r.get("ok") == Some(&Json::Bool(true)) { "the engine runs it" } else { "the engine would stop" });
    if r.get("types").is_some() {
        out += &format!("  packings: {}\n", field("types"));
    }
    if let Some(p) = r.get("ple") {
        out += &format!("  n-gram table: {}{}\n", p.get("status").map(Json::text).unwrap_or_default(), p.get("file").map_or(String::new(), |f| format!(", {} ({})", f.text(), p.get("type").map(Json::text).unwrap_or_default())));
    }
    if let Some(m) = r.get("mtp").filter(|m| **m != Json::Null) {
        out += &format!("  drafting head: {}{}\n", m.get("mode").map(Json::text).unwrap_or_default(), m.get("file").filter(|f| **f != Json::Null).map_or(String::new(), |f| format!(", {} ({})", f.text(), m.get("type").map(Json::text).unwrap_or_default())));
    }
    for (k, label) in [("errors", "error"), ("warnings", "warning")] {
        if let Some(Json::Array(items)) = r.get(k) {
            items.iter().for_each(|e| out += &format!("  {label}: {}\n", e.text()));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_file_that_is_not_there_is_an_error_in_the_report() {
        let r = super::report(std::path::Path::new("no-such-model.gguf"), &[]);
        assert_eq!(r.get("ok"), Some(&keyhole_engine::json::Json::Bool(false)));
        assert!(r.get("errors").unwrap().to_string().contains("no-such-model.gguf"), "{r}");
        // Its lines for a terminal say no architecture or size it does not have: they said "(,  GB)".
        let lines = super::plainly(&r);
        assert!(lines.starts_with("no-such-model: the engine would stop\n  error: ") && !lines.contains("GB") && !lines.contains("packings"), "{lines}");
    }
}
