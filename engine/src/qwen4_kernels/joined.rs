//! Two products' kernels as one (`joined`).
//!
//! A projection whose tensors a file holds in two packings (unsloth's files' attn_qkv_gate in a K-quant beside a
//! Q8_0 ssm_beta_alpha; ISTA-DASLab's files' BF16 attn_k and attn_v beside a Q8_0 attn_q) is a product of each part
//! into the one row (`into`). As two kernels they are two dispatches of every step, and wgpu puts a barrier between
//! two dispatches that write one buffer: the card ends the first before it starts the second. `joined` makes one
//! kernel of the two: the first kernel's workgroups, then the second's, each running the code it ran as a kernel of
//! its own, on the input and the output the two share. Every row keeps its sums, so its bits.

use std::collections::HashMap;

/// What the second kernel's own names end in within a joined kernel: its overrides are the joined kernel's constants
/// under their names with this behind them.
pub const SECOND: &str = "_2";

/// A product's kernel taken apart: the threads of a workgroup, its entry point's arguments (the builtin, the name,
/// the type), its bindings (the number, the name, the kind and type), the names it declares at the module's level
/// (but the entry point's), and its lines without the entry point's attributes, the entry point a function of
/// another name, each line with the binding it declares, if any, and whether it is of a structure's declaration.
struct Taken {
    threads: String,
    arguments: Vec<[String; 3]>,
    bindings: Vec<(u32, String, String)>,
    names: Vec<String>,
    lines: Vec<(String, Option<u32>, bool)>,
}

/// `source` taken apart, its entry point named `entry`; None where it is not written as the products' kernels are.
fn taken(source: &str, entry: &str) -> Option<Taken> {
    let mut t = Taken { threads: String::new(), arguments: vec![], bindings: vec![], names: vec![], lines: vec![] };
    let word = |text: &str| text.trim_start().chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect::<String>();
    let (mut depth, mut structure) = (0usize, false);
    for line in source.lines() {
        let code = line.split("//").next().unwrap_or("");
        let text = code.trim_start();
        let (mut kept, mut binding) = (line.to_string(), None);
        if depth == 0 {
            structure = text.starts_with("struct ");
            if text.starts_with("@compute") {
                t.threads = text.split("@workgroup_size(").nth(1)?.split(')').next()?.trim().to_string();
                continue;
            } else if let Some(rest) = text.strip_prefix("fn main(") {
                for argument in rest.split(") {").next()?.split(',') {
                    let (builtin, rest) = argument.trim().strip_prefix("@builtin(")?.split_once(')')?;
                    let (name, kind) = rest.split_once(':')?;
                    t.arguments.push([builtin.trim().to_string(), name.trim().to_string(), kind.trim().to_string()]);
                }
                kept = format!("fn {entry}({}) {{", t.arguments.iter().map(|[_, name, kind]| format!("{name}: {kind}")).collect::<Vec<_>>().join(", "));
            } else if let Some(rest) = text.strip_prefix("@group(0) @binding(") {
                let (number, rest) = rest.split_once(')')?;
                let (kind, rest) = rest.trim_start().strip_prefix("var<")?.split_once('>')?;
                let (name, of) = rest.split_once(':')?;
                let number: u32 = number.trim().parse().ok()?;
                t.bindings.push((number, name.trim().to_string(), format!("var<{}>: {}", kind.replace(' ', ""), of.split(';').next()?.replace(' ', ""))));
                t.names.push(name.trim().to_string());
                binding = Some(number);
            } else if let Some(rest) = ["override ", "const ", "fn ", "struct ", "alias "].iter().find_map(|start| text.strip_prefix(start)) {
                t.names.push(word(rest));
            } else if let Some(rest) = text.strip_prefix("var<") {
                t.names.push(word(rest.split_once('>')?.1));
            }
        }
        t.lines.push((kept, binding, structure));
        depth = (depth + code.matches('{').count()).saturating_sub(code.matches('}').count());
    }
    t.names.retain(|name| !name.is_empty());
    (!t.threads.is_empty() && !t.arguments.is_empty()).then_some(t)
}

/// `line` with each of `names` that is a name of the module's level given its new name: not a member (behind a dot),
/// and not a structure's field where it is declared (`field`: the line is of a structure's declaration).
fn renamed(line: &str, field: bool, names: &HashMap<String, String>) -> String {
    let (code, comment) = line.split_at(line.find("//").unwrap_or(line.len()));
    let chars: Vec<char> = code.chars().collect();
    let (mut out, mut i) = (String::new(), 0);
    while i < chars.len() {
        let start = i;
        if chars[i].is_ascii_digit() {
            // A number, with its suffix: no name starts within it.
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '.') {
                i += 1;
            }
            out.extend(&chars[start..i]);
        } else if chars[i].is_ascii_alphabetic() || chars[i] == '_' {
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            let member = out.trim_end().ends_with('.');
            let declared = field && chars[i..].iter().find(|c| !c.is_whitespace()) == Some(&':') && matches!(out.trim_end().chars().last(), None | Some('{') | Some(','));
            match names.get(&word) {
                Some(new) if !member && !declared => out.push_str(new),
                _ => out.push_str(&word),
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out + comment
}

/// One kernel of two products' kernels `first` and `second`, which read the same input and write the same output
/// (bindings 0, 2 and 3 of each: the run, the input, the output; binding 1: its matrix), each dispatched on its grid
/// of `grids` (x: the positions a workgroup takes; then y and z): the first's workgroups in the joined grid's first
/// layers of z, then the second's, each given the place it has in a dispatch of its own, so each computes what it
/// computed there. Bindings: the first's four, then the second's matrix. Constants: the first's, and the second's
/// under their names with `SECOND` behind them. The joined kernel's grid is returned with it. None where the two
/// cannot be one kernel: workgroups of different numbers of threads, other bindings, or an entry point that asks
/// for the grid.
pub fn joined(first: &str, second: &str, grids: [[u32; 3]; 2]) -> Option<(String, [u32; 3])> {
    let other = format!("main{SECOND}");
    let (a, b) = (taken(first, "main_1")?, taken(second, &other)?);
    let of = |t: &Taken, number: u32| t.bindings.iter().find(|b| b.0 == number).cloned();
    if a.threads != b.threads || a.bindings.len() != 4 || b.bindings.len() != 4 || of(&a, 1).is_none() || of(&b, 1).is_none() {
        return None;
    }
    let mut names: HashMap<String, String> = b.names.iter().map(|name| (name.clone(), format!("{name}{SECOND}"))).collect();
    for number in [0, 2, 3] {
        let (ours, theirs) = (of(&a, number)?, of(&b, number)?);
        if ours.2 != theirs.2 {
            return None;
        }
        names.insert(theirs.1, ours.1);
    }
    let run = of(&a, 0)?;
    if !run.2.starts_with("var<uniform>") {
        return None;
    }
    let mut builtins: Vec<(String, String)> = vec![];
    for [builtin, _, kind] in a.arguments.iter().chain(&b.arguments) {
        if builtin == "num_workgroups" {
            return None;
        }
        if !builtins.iter().any(|b| &b.0 == builtin) {
            builtins.push((builtin.clone(), kind.clone()));
        }
    }
    if !builtins.iter().any(|b| b.0 == "workgroup_id") {
        return None;
    }
    let [[ta, ya, za], [tb, yb, zb]] = grids;
    let call = |t: &Taken, entry: &str, below: u32| {
        let given: Vec<String> = t
            .arguments
            .iter()
            .map(|[builtin, _, _]| match builtin.as_str() {
                "workgroup_id" if below > 0 => format!("vec3<u32>(joined_at.x, joined_at.y, joined_at.z - {below}u)"),
                "workgroup_id" => "joined_at".to_string(),
                other => format!("joined_{other}"),
            })
            .collect();
        format!("{entry}({})", given.join(", "))
    };
    let header: Vec<String> = builtins.iter().map(|(builtin, kind)| format!("@builtin({builtin}) {}: {kind}", if builtin == "workgroup_id" { "joined_at".to_string() } else { format!("joined_{builtin}") })).collect();
    let mut text = String::from("// Two products' kernels as one (qwen4_kernels::joined): the first's workgroups, then the second's.\n");
    for (line, _, _) in &a.lines {
        text.push_str(line);
        text.push('\n');
    }
    for (line, binding, field) in &b.lines {
        match binding {
            Some(0 | 2 | 3) => {}
            Some(_) => {
                text.push_str(&renamed(&line.replacen("@binding(1)", "@binding(4)", 1), *field, &names));
                text.push('\n');
            }
            None => {
                text.push_str(&renamed(line, *field, &names));
                text.push('\n');
            }
        }
    }
    // A workgroup past a part's own grid, or past the run's last position in it, computed nothing that was written.
    text.push_str(&format!(
        "\n@compute @workgroup_size({})\nfn main({}) {{\n    let joined_run = {}.count; // the run's positions\n    if (joined_at.z < {za}u) {{\n        if (joined_at.y < {ya}u && joined_at.x * {ta}u < joined_run) {{\n            {};\n        }}\n    }} else if (joined_at.y < {yb}u && joined_at.x * {tb}u < joined_run) {{\n        {};\n    }}\n}}\n",
        a.threads,
        header.join(", "),
        run.1,
        call(&a, "main_1", 0),
        call(&b, &other, za)
    ));
    Some((text, [ta.min(tb), ya.max(yb), za + zb]))
}

/// The threads of a workgroup of `source`.
pub fn threads(source: &str) -> Option<usize> {
    source.split("@workgroup_size(").nth(1)?.split(')').next()?.trim().parse().ok()
}

/// A product's kernel of one row and 64 threads a workgroup (products.rs) as one of `slots` such workgroups in one, so
/// that it joins a kernel of larger workgroups (`joined`): each 64 threads take a row, with sums of their own, so the same
/// bits. Dispatch the matrix's rows / `slots` in y, which must divide them. None for a kernel written otherwise.
pub fn widened(source: &str, slots: usize) -> Option<String> {
    let once = [
        ("@workgroup_size(64)", format!("@workgroup_size({})", 64 * slots)),
        ("@builtin(local_invocation_index) lane: u32) {\n", format!("@builtin(local_invocation_index) lanes: u32) {{\n    let lane = lanes % 64u;\n    let slot = lanes / 64u; // its 64 threads among the workgroup's {slots}\n")),
        ("let tile = group.y + 256u * group.z;", format!("let tile = (group.y + 256u * group.z) * {slots}u + slot;")),
        ("    if (r0 >= ROWS) {\n        return;\n    }\n", String::new()),
        ("array<f32, R * T * 64>;", format!("array<f32, R * T * 64 * {slots}>;")),
    ];
    if !source.contains("const R = 1u;") || once.iter().any(|(from, _)| source.matches(from).count() != 1) {
        return None;
    }
    let text = once.iter().fold(source.to_string(), |text, (from, to)| text.replacen(from, to, 1));
    Some(text.replace("parts[", "parts[slot * R * T * 64u + "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4_kernels as k;

    fn valid(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}\n{source}", e.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("{e:?}\n{source}"));
    }

    /// Two kernels of the products' own frame, and a K-quant's with one of them: each joined kernel is a valid module
    /// with the first's bindings and the second's matrix behind them, on a grid that holds both.
    #[test]
    fn two_products_kernels_join_into_one() {
        let (row, first) = (12352, 12288);
        let (q8, bf) = (k::into(k::q8(1, 1), row, 0), k::into(k::bf16s(1, 1), row, first));
        let (text, grid) = joined(&q8, &bf, [[1, 256, 48], [1, 256, 1]]).expect("two kernels of 64 threads");
        assert_eq!(grid, [1, 256, 49]);
        assert!(text.contains("@group(0) @binding(4) var<storage, read> w_2"), "{text}");
        assert!(text.contains("override ROWS_2: u32;") && text.contains("fn main_1(group: vec3<u32>, lane: u32) {") && text.contains("fn main_2(group: vec3<u32>, lane: u32) {"), "{text}");
        assert_eq!(text.matches("@compute").count(), 1);
        valid(&text);
        // Runs of other lengths: the grid's x is the fewer positions a workgroup of either takes.
        let (q8, bf) = (k::into(k::q8(1, 4), row, 0), k::into(k::bf16s(1, 2), row, first));
        let (text, grid) = joined(&q8, &bf, [[4, 256, 48], [2, 256, 1]]).expect("two kernels of 64 threads");
        assert_eq!(grid, [2, 256, 49]);
        valid(&text);
        for kq in [crate::kquants::Kq::Q5k, crate::kquants::Kq::Iq4xs, crate::kquants::Kq::Q3k] {
            let dense = k::into(crate::kquant_kernels::product(kq, 1, 1), row, 0);
            let (text, _) = joined(&dense, &k::into(k::q8(1, 1), row, first), [[1, 256, 24], [1, 256, 1]]).expect("two kernels of 64 threads");
            valid(&text);
            let (text, _) = joined(&dense, &k::into(k::bf16s(1, 1), row, first), [[1, 256, 24], [1, 256, 1]]).expect("two kernels of 64 threads");
            valid(&text);
        }
        // A first kernel of larger workgroups, as a turned matrix's, with several of the second's in one of them.
        for (shape, slots, t) in [("m1x1x256/w4/t", 4usize, 1usize), ("m4x1x1024/w16/t", 16, 4), ("m8x1x512/w8/t", 8, 4)] {
            let shape: crate::kquant_wide::Dense = shape.parse().expect("a shape");
            let dense = crate::kquant_wide::into(crate::kquant_wide::product_for(crate::kquants::Kq::Q5k, 2048, shape), row, 0);
            assert_eq!(threads(&dense), Some(64 * slots));
            let second = k::into(k::q8(1, t), row, first);
            assert!(joined(&dense, &second, [shape.grid(first), [t as u32, 256, 1]]).is_none(), "workgroups of two sizes");
            let wide = widened(&second, slots).expect("a product of one row a workgroup");
            let (text, grid) = joined(&dense, &wide, [shape.grid(first), [t as u32, (64 / slots) as u32, 1]]).expect("two kernels of as many threads");
            assert_eq!(grid[2], shape.grid(first)[2] + 1);
            valid(&text);
        }
        assert!(widened(&k::q8(4, 1), 4).is_none() && widened("fn other() {}", 4).is_none());
        // A kernel that is none of the products' (no entry point as theirs) joins with nothing.
        assert!(joined("fn other() {}", &bf, [[1, 1, 1], [1, 1, 1]]).is_none());
    }

    #[test]
    fn a_name_keeps_its_members_and_fields() {
        let names: HashMap<String, String> = [("w", "w_2"), ("scale", "scale_2")].into_iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
        assert_eq!(renamed("    let a = w[4u * w0] * four.w + scale(0x0fu); // w", false, &names), "    let a = w_2[4u * w0] * four.w + scale_2(0x0fu); // w");
        assert_eq!(renamed("    scale: f32,", true, &names), "    scale: f32,");
        assert_eq!(renamed("struct scale { d: vec2<f32>, w: u32,", true, &names), "struct scale_2 { d: vec2<f32>, w: u32,");
    }
}
