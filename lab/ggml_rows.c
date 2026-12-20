/*
 * ggml's own weight decoders as a small command: packed blocks on standard input, the weights as
 * 32-bit floats on standard output.
 *
 *     ggml_rows TYPE COUNT < packed > weights     TYPE a ggml type's name (q3_K, iq2_xs, ...) or its number
 *     ggml_rows list                              the types it decodes: number, name, weights and bytes a block
 *
 * COUNT weights take COUNT / (weights a block) blocks of the type's bytes; the input must hold
 * exactly that many bytes. The decoding is ggml's dequantize_row_* functions themselves: this file
 * is linked with llama.cpp's ggml/src/ggml-quants.c, compiled unchanged (lab/ggml_rows.sh builds
 * it and says which commit and which compiler flags). Nothing here decodes a weight.
 *
 * ggml-quants.c also holds ggml's quantizers, which call four functions of ggml.c. They are never
 * called by a decoder; the stubs below stop the program if one ever is.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "ggml-quants.h"

typedef void (*decoder)(const void *x, float *y, int64_t k);

static const struct {
    int type;
    const char *name;
    int weights;  /* weights a block */
    int bytes;    /* bytes a block, the size of ggml-common.h's block structure */
    decoder decode;
} TYPES[] = {
    {GGML_TYPE_Q2_K, "q2_K", QK_K, sizeof(block_q2_K), (decoder)dequantize_row_q2_K},
    {GGML_TYPE_Q3_K, "q3_K", QK_K, sizeof(block_q3_K), (decoder)dequantize_row_q3_K},
    {GGML_TYPE_Q4_K, "q4_K", QK_K, sizeof(block_q4_K), (decoder)dequantize_row_q4_K},
    {GGML_TYPE_Q5_K, "q5_K", QK_K, sizeof(block_q5_K), (decoder)dequantize_row_q5_K},
    {GGML_TYPE_Q6_K, "q6_K", QK_K, sizeof(block_q6_K), (decoder)dequantize_row_q6_K},
    {GGML_TYPE_IQ2_XXS, "iq2_xxs", QK_K, sizeof(block_iq2_xxs), (decoder)dequantize_row_iq2_xxs},
    {GGML_TYPE_IQ2_XS, "iq2_xs", QK_K, sizeof(block_iq2_xs), (decoder)dequantize_row_iq2_xs},
    {GGML_TYPE_IQ3_XXS, "iq3_xxs", QK_K, sizeof(block_iq3_xxs), (decoder)dequantize_row_iq3_xxs},
    {GGML_TYPE_IQ1_S, "iq1_s", QK_K, sizeof(block_iq1_s), (decoder)dequantize_row_iq1_s},
    {GGML_TYPE_IQ3_S, "iq3_s", QK_K, sizeof(block_iq3_s), (decoder)dequantize_row_iq3_s},
    {GGML_TYPE_IQ2_S, "iq2_s", QK_K, sizeof(block_iq2_s), (decoder)dequantize_row_iq2_s},
    {GGML_TYPE_IQ4_XS, "iq4_xs", QK_K, sizeof(block_iq4_xs), (decoder)dequantize_row_iq4_xs},
    {GGML_TYPE_IQ1_M, "iq1_m", QK_K, sizeof(block_iq1_m), (decoder)dequantize_row_iq1_m},
    {GGML_TYPE_Q2_0, "q2_0", QK2_0, sizeof(block_q2_0), (decoder)dequantize_row_q2_0},
};
#define NTYPES ((int)(sizeof(TYPES) / sizeof(TYPES[0])))

/* The four functions of ggml.c that ggml-quants.c's quantizers call. */
void ggml_abort(const char *file, int line, const char *fmt, ...) {
    fprintf(stderr, "ggml_rows: ggml_abort called from %s:%d (%s)\n", file, line, fmt);
    exit(3);
}
static void unexpected(const char *name) {
    fprintf(stderr, "ggml_rows: %s called; no decoder calls it\n", name);
    exit(3);
}
size_t ggml_row_size(enum ggml_type type, int64_t ne) { (void)type; (void)ne; unexpected("ggml_row_size"); return 0; }
size_t ggml_type_size(enum ggml_type type) { (void)type; unexpected("ggml_type_size"); return 0; }
const char *ggml_type_name(enum ggml_type type) { (void)type; unexpected("ggml_type_name"); return 0; }

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "list") == 0) {
        for (int t = 0; t < NTYPES; t++) {
            printf("%d %s %d %d\n", TYPES[t].type, TYPES[t].name, TYPES[t].weights, TYPES[t].bytes);
        }
        return 0;
    }
    if (argc != 3) {
        fprintf(stderr, "usage: ggml_rows TYPE COUNT < packed > weights, or ggml_rows list\n");
        return 2;
    }
    int t = 0;
    char *end;
    long number = strtol(argv[1], &end, 10);
    for (; t < NTYPES; t++) {
        if (*end == 0 ? TYPES[t].type == number : strcasecmp(TYPES[t].name, argv[1]) == 0) {
            break;
        }
    }
    if (t == NTYPES) {
        fprintf(stderr, "ggml_rows: no decoder for type %s (ggml_rows list says which there are)\n", argv[1]);
        return 2;
    }
    long long count = strtoll(argv[2], &end, 10);
    if (*end != 0 || count <= 0 || count % TYPES[t].weights != 0) {
        fprintf(stderr, "ggml_rows: COUNT must be a positive multiple of %d for %s\n", TYPES[t].weights, TYPES[t].name);
        return 2;
    }
    size_t bytes = (size_t)(count / TYPES[t].weights) * (size_t)TYPES[t].bytes;
    unsigned char *packed = malloc(bytes + 1);
    float *weights = malloc((size_t)count * sizeof(float));
    if (!packed || !weights) {
        fprintf(stderr, "ggml_rows: out of memory\n");
        return 3;
    }
    size_t got = fread(packed, 1, bytes + 1, stdin);
    if (got != bytes) {
        fprintf(stderr, "ggml_rows: %lld weights of %s take %zu bytes; the input held %s%zu\n", count, TYPES[t].name, bytes,
                got > bytes ? "more than " : "", got > bytes ? bytes : got);
        return 2;
    }
    TYPES[t].decode(packed, weights, count);
    if (fwrite(weights, sizeof(float), (size_t)count, stdout) != (size_t)count || fflush(stdout) != 0) {
        fprintf(stderr, "ggml_rows: could not write the weights\n");
        return 3;
    }
    return 0;
}
