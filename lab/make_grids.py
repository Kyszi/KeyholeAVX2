"""Write the lookup tables of ggml's IQ packings from ggml-common.h, for the lab and for the engine.

    python -I lab/make_grids.py HEADER [COMMIT]

HEADER is llama.cpp's ggml/src/ggml-common.h; COMMIT names the commit it was taken from (by default
cd2112da81ab533ee19315bb1dc94c128f368a44, the one the lab's decoders follow). It reads the tables
iq2xxs_grid, iq2xs_grid, iq2s_grid, iq3xxs_grid, iq3s_grid, iq1s_grid, ksigns_iq2xs and kmask_iq2xs,
and the constants IQ1S_DELTA and IQ1M_DELTA, and writes them, generated and not to be edited by hand,
to lab/kquant_grids.py (numpy arrays) and engine/src/kquant_grids.rs (Rust statics, with a test that
pins a hash of each table). The hash of a table is FNV-1a of 64 bits over its values' little-endian
bytes; lab/kquants.py's selfcheck pins the same hashes.
"""
import hashlib
import os
import re
import sys

COMMIT = "cd2112da81ab533ee19315bb1dc94c128f368a44"
TABLES = ["iq2xxs_grid", "iq2xs_grid", "iq2s_grid", "iq3xxs_grid", "iq3s_grid", "iq1s_grid", "ksigns_iq2xs", "kmask_iq2xs"]
CONSTANTS = ["IQ1S_DELTA", "IQ1M_DELTA"]
WIDTH = {"uint64_t": 8, "uint32_t": 4, "uint8_t": 1}
RUST = {"uint64_t": "u64", "uint32_t": "u32", "uint8_t": "u8"}
NUMPY = {"uint64_t": "<u8", "uint32_t": "<u4", "uint8_t": "u1"}
LICENSE = """MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE."""


def fnv1a64(data):
    """FNV-1a, 64 bits, of a run of bytes."""
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def table_hash(ctype, values):
    return fnv1a64(b"".join(v.to_bytes(WIDTH[ctype], "little") for v in values))


def read(header):
    """The tables and constants of ggml-common.h: {name: (C type, values)}, {name: text of the float}."""
    text = open(header, encoding="utf-8").read()
    defines = dict(re.findall(r"^#define\s+(\w+)\s+(\S+)", text, re.M))
    tables = {}
    for ctype, name, size, body in re.findall(r"GGML_TABLE_BEGIN\((\w+),\s*(\w+),\s*(\w+)\)(.*?)GGML_TABLE_END\(\)", text, re.S):
        if name not in TABLES:
            continue
        assert name not in tables, f"{name} is defined twice"
        body = re.sub(r"//[^\n]*", "", body)
        values = [int(v, 0) for v in re.findall(r"0x[0-9a-fA-F]+|\d+", body)]
        size = int(defines.get(size, size))
        assert len(values) == size, f"{name}: {len(values)} values for a size of {size}"
        assert all(0 <= v < 1 << (8 * WIDTH[ctype]) for v in values), f"{name}: a value does not fit {ctype}"
        tables[name] = (ctype, values)
    missing = [t for t in TABLES if t not in tables]
    assert not missing, f"not found in {header}: {missing}"
    constants = {}
    for name in CONSTANTS:
        m = re.fullmatch(r"(\d+\.\d+)f", defines[name])
        assert m, f"{name} is {defines[name]}"
        constants[name] = m.group(1)
    return tables, constants


def lines(values, per, fmt):
    return [", ".join(fmt(v) for v in values[i:i + per]) + "," for i in range(0, len(values), per)]


def write_python(path, tables, constants, source):
    out = ['"""' + source + "\n\n" + LICENSE + '\n"""', "import numpy as np", ""]
    for name in TABLES:
        ctype, values = tables[name]
        per, fmt = {8: (4, "0x{:016x}".format), 4: (8, "0x{:08x}".format), 1: (16, "{:3d}".format)}[WIDTH[ctype]]
        out.append(f"{name.upper()} = np.array([")
        out += ["    " + line for line in lines(values, per, fmt)]
        out += [f'], dtype="{NUMPY[ctype]}")  # {ctype} {name}[{len(values)}]', ""]
    for name, value in constants.items():
        out.append(f"{name} = np.float32({value})  # #define {name} {value}f")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


def write_rust(path, tables, constants, source):
    out = ["//! " + line if line else "//!" for line in (source + "\n\n" + LICENSE).split("\n")]
    out.append("")
    for name in TABLES:
        ctype, values = tables[name]
        per, fmt = {8: (4, "0x{:016x}".format), 4: (8, "0x{:08x}".format), 1: (16, "{:3d}".format)}[WIDTH[ctype]]
        out += [f"/// ggml-common.h's `{ctype} {name}[{len(values)}]`.", "#[rustfmt::skip]",
                f"pub static {name.upper()}: [{RUST[ctype]}; {len(values)}] = ["]
        out += ["    " + line for line in lines(values, per, fmt)]
        out += ["];", ""]
    for name, value in constants.items():
        out += [f"/// ggml-common.h's `#define {name} {value}f`.", f"pub const {name}: f32 = {value};", ""]
    out += [
        "#[cfg(test)]",
        "mod tests {",
        "    use super::*;",
        "",
        "    /// FNV-1a, 64 bits, of a run of bytes.",
        "    fn fnv1a64(bytes: impl Iterator<Item = u8>) -> u64 {",
        "        bytes.fold(0xcbf2_9ce4_8422_2325_u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3))",
        "    }",
        "",
        "    /// Each table hashed over its values' little-endian bytes: the hashes lab/make_grids.py computed from",
        "    /// ggml-common.h, which lab/kquants.py's selfcheck pins too.",
        "    #[test]",
        "    fn the_tables_are_ggmls() {",
    ]
    for name in TABLES:
        out.append(f"        assert_eq!(fnv1a64({name.upper()}.iter().flat_map(|v| v.to_le_bytes())), 0x{table_hash(*tables[name]):016x}, \"{name}\");")
    out += ["    }", "}"]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


def main(header, commit=COMMIT):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tables, constants = read(header)
    sha = hashlib.sha256(open(header, "rb").read()).hexdigest()
    source = (f"The lookup tables of ggml's IQ packings, copied from llama.cpp's ggml/src/ggml-common.h at commit\n{commit}"
              f"\n(sha256 of that file: {sha}).\n\nGenerated by lab/make_grids.py from that file: do not edit by hand; run it again instead."
              "\nThe tables are ggml's, under llama.cpp's license:")
    write_python(os.path.join(root, "lab", "kquant_grids.py"), tables, constants, source)
    write_rust(os.path.join(root, "engine", "src", "kquant_grids.rs"), tables, constants, source)
    for name in TABLES:
        ctype, values = tables[name]
        print(f"{name:14} {ctype:9} {len(values):5} values, FNV-1a 0x{table_hash(ctype, values):016x}")
    print(f"wrote lab/kquant_grids.py and engine/src/kquant_grids.rs from {header} (sha256 {sha})")


if __name__ == "__main__":
    if len(sys.argv) in (2, 3):
        main(*sys.argv[1:])
    else:
        sys.exit(__doc__)
