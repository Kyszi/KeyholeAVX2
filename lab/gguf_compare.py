"""Two GGUF files' headers side by side: their tensors and their settings. Header only, from the first bytes of each file,
so that a file on a server can be compared from a range request of its first megabytes (results/swift.md, "The headers").

    python -I lab/gguf_compare.py size FILE       how many bytes the header takes (to the start of the tensors' data)
    python -I lab/gguf_compare.py compare A B     each tensor's name, packing and shape, of A against B; whether the
                                                  table's order and each tensor's place in the data are the same; then
                                                  the settings whose values differ (an array by its length and a hash)

A and B may be whole files or their first bytes only, as long as those hold the header (about 11 MB for Qwen4-35B-A3B's
files). The status is 1 where the tensors differ, 2 where a file's bytes end inside its header.
"""
import hashlib
import struct
import sys

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
         13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
         22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16"}


class Short(Exception):
    pass


class Reader:
    def __init__(self, data):
        self.data, self.at = data, 0

    def take(self, n):
        if self.at + n > len(self.data):
            raise Short(f"the bytes end at {len(self.data)}, the header goes on past {self.at + n}")
        b = self.data[self.at:self.at + n]
        self.at += n
        return b

    def u(self, fmt):
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))[0]

    def string(self):
        return self.take(self.u("Q")).decode("utf-8", "replace")

    def value(self, kind):
        scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if kind in scalar:
            return self.u(scalar[kind])
        if kind == 8:
            return self.string()
        if kind == 9:
            inner, n = self.u("I"), self.u("Q")
            items = [self.value(inner) for _ in range(n)]
            return ("array", n, hashlib.sha256(repr(items).encode()).hexdigest()[:16])
        raise ValueError(f"unknown value type {kind}")


def header(data):
    r = Reader(data)
    if r.take(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version, tensors, kvs = r.u("I"), r.u("Q"), r.u("Q")
    settings = {}
    for _ in range(kvs):
        key = r.string()
        settings[key] = r.value(r.u("I"))
    table = []
    for _ in range(tensors):
        name = r.string()
        dims = [r.u("Q") for _ in range(r.u("I"))]
        kind, offset = r.u("I"), r.u("Q")
        table.append((name, TYPES.get(kind, str(kind)), tuple(dims), offset))
    align = settings.get("general.alignment", 32)
    start = (r.at + align - 1) // align * align
    return version, settings, table, start


def load(path, most=64 << 20):
    """The file's first `most` bytes (64 MB): a header is a few MB; a model file is tens of GB."""
    with open(path, "rb") as f:
        return f.read(most)


def main():
    what = sys.argv[1]
    try:
        if what == "size":
            version, settings, table, start = header(load(sys.argv[2]))
            print(f"{sys.argv[2]}: GGUF v{version}, {len(settings)} settings, {len(table)} tensors, the data from byte {start}")
            return 0
        a, b = (header(load(p)) for p in sys.argv[2:4])
    except Short as e:
        print(f"short: {e}")
        return 2
    (_, sa, ta, da), (_, sb, tb, db) = a, b
    print(f"A: {len(ta)} tensors, {len(sa)} settings, data from byte {da}")
    print(f"B: {len(tb)} tensors, {len(sb)} settings, data from byte {db}")
    differ = 0
    na, nb = [t[0] for t in ta], [t[0] for t in tb]
    if set(na) != set(nb) or len(na) != len(nb):
        print(f"tensor names differ: only in A {sorted(set(na) - set(nb))[:10]}, only in B {sorted(set(nb) - set(na))[:10]}")
        differ += 1
    bname = {t[0]: t for t in tb}
    for name, kind, dims, offset in ta:
        other = bname.get(name)
        if other and (kind, dims) != other[1:3]:
            differ += 1
            if differ <= 20:
                print(f"  {name}: A {kind} {list(dims)}, B {other[1]} {list(other[2])}")
    # The order of the table and of the data: another order is another file's layout, the same tensors.
    same_at = sum(1 for name, _, _, offset in ta if name in bname and bname[name][3] == offset)
    print(f"the table's order {'the same' if na == nb else 'another'}; {same_at} of {len(ta)} tensors at the same offset in the data")
    kinds = {}
    for _, kind, _, _ in ta:
        kinds[kind] = kinds.get(kind, 0) + 1
    print(f"A's packings: {dict(sorted(kinds.items()))}")
    print("tensors: " + ("every name, type and shape the same" if not differ else f"{differ} differ"))
    keys = sorted(set(sa) | set(sb))
    changed = [k for k in keys if sa.get(k) != sb.get(k)]
    print(f"settings that differ ({len(changed)} of {len(keys)}):")
    for k in changed:
        show = lambda v: v if not isinstance(v, str) or len(v) < 120 else v[:117] + "..."
        print(f"  {k}: A {show(sa.get(k, '(none)'))!r}; B {show(sb.get(k, '(none)'))!r}")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
