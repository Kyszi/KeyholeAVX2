#!/usr/bin/env bash
# Builds ggml_rows (lab/ggml_rows.c): ggml's own dequantize_row_* functions as a command, compiled
# from llama.cpp's ggml/src/ggml-quants.c unchanged. Run it on Linux, or in WSL on Windows, with gcc:
#
#     bash lab/ggml_rows.sh [SRC [OUT [EXTRA_FLAGS]]]
#
# SRC (default results/cache/ggml/cd2112da) holds these files of llama.cpp at commit
# cd2112da81ab533ee19315bb1dc94c128f368a44, at their paths in that repository, each fetched from
# https://raw.githubusercontent.com/ggml-org/llama.cpp/cd2112da81ab533ee19315bb1dc94c128f368a44/PATH
# (this script downloads nothing):
#
#     ggml/src/ggml-quants.c ggml/src/ggml-quants.h ggml/src/ggml-common.h ggml/src/ggml-impl.h
#     ggml/src/ggml-cpu/ggml-cpu-impl.h ggml/include/ggml.h ggml/include/gguf.h
#     ggml/include/ggml-cpu.h ggml/include/ggml-backend.h ggml/include/ggml-alloc.h
#
# OUT (default results/cache/ggml/ggml_rows) is the program written. EXTRA_FLAGS are added after
# the flags below, so that a later flag wins; they are for comparing builds, not for the harness.
#
# The flags keep the arithmetic as the C code writes it:
#   -std=c11              ISO C, whose default in gcc is also -ffp-contract=off.
#   -ffp-contract=off     no a * b + c fused into one rounding. Of the decoders built here, those of
#                         Q2_K, Q4_K and Q5_K compute d * q - m, which a compiler may fuse (with
#                         -mfma, or on AArch64, whose base instruction set has it); the others only
#                         multiply, or add before they multiply. A fused build gives the same bits,
#                         because each product d * q is exact in float (results/quants.md, "Ten
#                         low-bit packings against ggml's own decoders"); the flag keeps the build
#                         as written all the same.
#   no -ffast-math        nothing reassociated, no flush of subnormals to zero, no reciprocals.
#   -fno-strict-aliasing  the IQ1_M decoder reads its uint8_t scales through a uint16_t pointer.
#   x86-64's default      SSE arithmetic in float, no x87 extended precision (FLT_EVAL_METHOD 0).
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
src=${1:-$root/results/cache/ggml/cd2112da}
out=${2:-$root/results/cache/ggml/ggml_rows}
extra=${3:-}
for f in ggml/src/ggml-quants.c ggml/src/ggml-quants.h ggml/src/ggml-common.h ggml/src/ggml-impl.h \
         ggml/src/ggml-cpu/ggml-cpu-impl.h ggml/include/ggml.h ggml/include/gguf.h \
         ggml/include/ggml-cpu.h ggml/include/ggml-backend.h ggml/include/ggml-alloc.h; do
    if [ ! -f "$src/$f" ]; then
        echo "ggml_rows.sh: $src/$f is missing (see the top of this script for where it comes from)" >&2
        exit 1
    fi
done
flags="-std=c11 -O2 -ffp-contract=off -fno-strict-aliasing -Wall -Wno-unused-function"
mkdir -p "$(dirname "$out")"
objdir=$(mktemp -d)
trap 'rm -rf "$objdir"' EXIT
# shellcheck disable=SC2086
gcc $flags $extra -I "$src/ggml/include" -I "$src/ggml/src" -c "$src/ggml/src/ggml-quants.c" -o "$objdir/ggml-quants.o"
# shellcheck disable=SC2086
gcc $flags $extra -I "$src/ggml/include" -I "$src/ggml/src" -c "$root/lab/ggml_rows.c" -o "$objdir/ggml_rows.o"
# shellcheck disable=SC2086
gcc $flags $extra "$objdir/ggml-quants.o" "$objdir/ggml_rows.o" -lm -o "$out"
echo "built $out with $(gcc --version | head -n 1): gcc $flags $extra"
sha256sum "$src/ggml/src/ggml-quants.c" "$src/ggml/src/ggml-common.h"
