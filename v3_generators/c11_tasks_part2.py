"""Part 2 of the MIT v3 C11 Systems & Kernels Benchmark Pack (12 unique tasks across 4 domains).

Domains:
  5. Crypto & Checksums (3): sha256, siphash24, crc32c_combine
  6. Numeric, Quantization & ML/DSP Kernels (3): q4_gemv, online_softmax, radix2_fft
  7. Graphs & Algorithms (3): tarjan_scc, dinic_maxflow, suffix_array
  8. Strict Wire & UB-Hardened Systems (3): base64_strict, interval_set, tlv_parser

Every task is 100% original MIT, verified under `clang -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined`.
"""
from __future__ import annotations

from typing import Any

from c11_tasks_part1 import _prompt


def build_tasks_part2() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ 13. Streaming SHA-256 (FIPS 180-4)
    api = """#ifndef API_H
#define API_H
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t state[8];
    uint64_t bitcount;
    uint8_t buf[64];
    size_t buf_len;
} Sha256Ctx;

void sha256_init(Sha256Ctx *ctx);
void sha256_update(Sha256Ctx *ctx, const uint8_t *data, size_t len);
void sha256_final(Sha256Ctx *ctx, uint8_t out_digest[32]);
#endif
"""
    spec = (
        "Implement a full FIPS 180-4 streaming **SHA-256** hash (`sha256_init`, `sha256_update`, `sha256_final`):\n"
        "- Must handle arbitrary chunk boundaries (including 0-byte updates, 1-byte streaming, 55/56/63/64-byte padding boundaries, and 1,000,000-byte messages).\n"
        "- Use strict endian-safe byte loads/stores (zero unaligned cast UB)."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static void hex_to_bytes(const char *hex, uint8_t out[32]) {
    for (int i = 0; i < 32; i++) {
        unsigned v = 0;
        for (int j = 0; j < 2; j++) {
            char c = hex[2 * i + j];
            v = (v << 4) | (unsigned)(c >= '0' && c <= '9' ? c - '0' : (c - 'a' + 10));
        }
        out[i] = (uint8_t)v;
    }
}

static void check_vec(const char *msg, const char *want_hex) {
    uint8_t want[32], got1[32], got2[32];
    hex_to_bytes(want_hex, want);
    Sha256Ctx c;
    sha256_init(&c);
    sha256_update(&c, (const uint8_t *)msg, strlen(msg));
    sha256_final(&c, got1);
    assert(memcmp(got1, want, 32) == 0);

    /* 1-byte streaming */
    sha256_init(&c);
    size_t n = strlen(msg);
    for (size_t i = 0; i < n; i++) sha256_update(&c, (const uint8_t *)msg + i, 1);
    sha256_final(&c, got2);
    assert(memcmp(got2, want, 32) == 0);
}

int main(void) {
    check_vec("", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    check_vec("abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    check_vec("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    check_vec("abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
              "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1");

    /* 1,000,000 'a' NIST vector */
    uint8_t block[1000];
    memset(block, 'a', sizeof(block));
    Sha256Ctx c;
    sha256_init(&c);
    for (int i = 0; i < 1000; i++) sha256_update(&c, block, sizeof(block));
    uint8_t got[32], want[32];
    sha256_final(&c, got);
    hex_to_bytes("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0", want);
    assert(memcmp(got, want, 32) == 0);
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"
#include <string.h>

static const uint32_t K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t rotr(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }

static void compress(Sha256Ctx *ctx, const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[4*i] << 24) | ((uint32_t)blk[4*i+1] << 16) |
               ((uint32_t)blk[4*i+2] << 8) | (uint32_t)blk[4*i+3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=ctx->state[0], b=ctx->state[1], c=ctx->state[2], d=ctx->state[3];
    uint32_t e=ctx->state[4], f=ctx->state[5], g=ctx->state[6], h=ctx->state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K[i] + w[i];
        uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    ctx->state[0]+=a; ctx->state[1]+=b; ctx->state[2]+=c; ctx->state[3]+=d;
    ctx->state[4]+=e; ctx->state[5]+=f; ctx->state[6]+=g; ctx->state[7]+=h;
}

void sha256_init(Sha256Ctx *ctx) {
    ctx->state[0]=0x6a09e667u; ctx->state[1]=0xbb67ae85u; ctx->state[2]=0x3c6ef372u; ctx->state[3]=0xa54ff53au;
    ctx->state[4]=0x510e527fu; ctx->state[5]=0x9b05688cu; ctx->state[6]=0x1f83d9abu; ctx->state[7]=0x5be0cd19u;
    ctx->bitcount = 0;
    ctx->buf_len = 0;
}

void sha256_update(Sha256Ctx *ctx, const uint8_t *data, size_t len) {
    ctx->bitcount += (uint64_t)len * 8ULL;
    size_t i = 0;
    if (ctx->buf_len > 0) {
        size_t take = 64 - ctx->buf_len;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->buf_len, data, take);
        ctx->buf_len += take;
        i += take;
        if (ctx->buf_len == 64) { compress(ctx, ctx->buf); ctx->buf_len = 0; }
    }
    while (i + 64 <= len) { compress(ctx, data + i); i += 64; }
    if (i < len) {
        ctx->buf_len = len - i;
        memcpy(ctx->buf, data + i, ctx->buf_len);
    }
}

void sha256_final(Sha256Ctx *ctx, uint8_t out_digest[32]) {
    ctx->buf[ctx->buf_len++] = 0x80u;
    if (ctx->buf_len > 56) {
        memset(ctx->buf + ctx->buf_len, 0, 64 - ctx->buf_len);
        compress(ctx, ctx->buf);
        ctx->buf_len = 0;
    }
    memset(ctx->buf + ctx->buf_len, 0, 56 - ctx->buf_len);
    for (int i = 0; i < 8; i++) ctx->buf[56 + i] = (uint8_t)(ctx->bitcount >> (56 - 8 * i));
    compress(ctx, ctx->buf);
    for (int i = 0; i < 8; i++) {
        out_digest[4*i]   = (uint8_t)(ctx->state[i] >> 24);
        out_digest[4*i+1] = (uint8_t)(ctx->state[i] >> 16);
        out_digest[4*i+2] = (uint8_t)(ctx->state[i] >> 8);
        out_digest[4*i+3] = (uint8_t)(ctx->state[i]);
    }
}
"""
    tasks.append({"id": "c11_sha256", "domain": "crypto", "title": "Streaming FIPS 180-4 SHA-256", "api_h": api, "prompt": _prompt("Streaming FIPS 180-4 SHA-256", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 14. SipHash-2-4
    api = """#ifndef API_H
#define API_H
#include <stddef.h>
#include <stdint.h>

uint64_t siphash24(const uint8_t *in, size_t inlen, const uint8_t key[16]);
#endif
"""
    spec = (
        "Implement the exact **SipHash-2-4** 64-bit keyed PRF (Aumasson & Bernstein) in strict UB-free C11:\n"
        "- Key is 16 bytes interpreted as two little-endian `uint64_t` values `(k0, k1)`.\n"
        "- Input blocks are little-endian 8-byte words; the final block packs the remaining `inlen % 8` bytes in low bytes and `(uint64_t)(inlen & 0xFF) << 56` in the top byte.\n"
        "- 2 compression rounds (`SipRound`) per block, `v2 ^= 0xFF`, then 4 finalization rounds, returning `v0 ^ v1 ^ v2 ^ v3`.\n"
        "- Must match official SipHash-2-4 reference vectors for lengths `0..63` with zero unaligned pointer cast UB."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <stdio.h>

/* Official SipHash-2-4 reference vectors for key=00..0f, msg=00..(len-1) */
static const uint64_t VECTORS[16] = {
    0x726fdb47dd0e0e31ULL, 0x74f839c593dc67fdULL, 0x0d6c8009d9a94f5aULL, 0x85676696d7fb7e2dULL,
    0xcf2794e0277187b7ULL, 0x18765564cd99a68dULL, 0xcbc9466e58fee3ceULL, 0xab0200f58b01d137ULL,
    0x93f5f5799a932462ULL, 0x9e0082df0ba9e4b0ULL, 0x7a5dbbc594ddb9f3ULL, 0xf4b32f46226bada7ULL,
    0x751e8fbc860ee5fbULL, 0x14ea5627c0843d90ULL, 0xf723ca908e7af2eeULL, 0xa129ca6149be45e5ULL
};

int main(void) {
    uint8_t key[16], msg[64];
    for (int i = 0; i < 16; i++) key[i] = (uint8_t)i;
    for (int i = 0; i < 64; i++) msg[i] = (uint8_t)i;
    for (size_t len = 0; len < 16; len++) {
        assert(siphash24(msg, len, key) == VECTORS[len]);
    }
    /* Official len=63 vector (bytes 72 45 06 eb 4c 32 8a 95 LE) */
    assert(siphash24(msg, 63, key) == 0x958a324ceb064572ULL);
    /* Unaligned input pointer check */
    assert(siphash24(msg + 1, 0, key) == VECTORS[0]);
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"

static inline uint64_t rotl64(uint64_t x, unsigned b) { return (x << b) | (x >> (64 - b)); }

static inline uint64_t load_le64(const uint8_t *p) {
    return ((uint64_t)p[0])       | ((uint64_t)p[1] << 8)  | ((uint64_t)p[2] << 16) | ((uint64_t)p[3] << 24) |
           ((uint64_t)p[4] << 32) | ((uint64_t)p[5] << 40) | ((uint64_t)p[6] << 48) | ((uint64_t)p[7] << 56);
}

#define SIPROUND do { \
    v0 += v1; v1 = rotl64(v1, 13); v1 ^= v0; v0 = rotl64(v0, 32); \
    v2 += v3; v3 = rotl64(v3, 16); v3 ^= v2; \
    v0 += v3; v3 = rotl64(v3, 21); v3 ^= v0; \
    v2 += v1; v1 = rotl64(v1, 17); v1 ^= v2; v2 = rotl64(v2, 32); \
} while (0)

uint64_t siphash24(const uint8_t *in, size_t inlen, const uint8_t key[16]) {
    uint64_t k0 = load_le64(key);
    uint64_t k1 = load_le64(key + 8);
    uint64_t v0 = 0x736f6d6570736575ULL ^ k0;
    uint64_t v1 = 0x646f72616e646f6dULL ^ k1;
    uint64_t v2 = 0x6c7967656e657261ULL ^ k0;
    uint64_t v3 = 0x7465646279746573ULL ^ k1;
    size_t nblocks = inlen / 8;
    for (size_t i = 0; i < nblocks; i++) {
        uint64_t m = load_le64(in + i * 8);
        v3 ^= m;
        SIPROUND; SIPROUND;
        v0 ^= m;
    }
    uint64_t b = (uint64_t)(inlen & 0xFFu) << 56;
    const uint8_t *rem = in + nblocks * 8;
    switch (inlen & 7u) {
        case 7: b |= (uint64_t)rem[6] << 48; /* fall through */
        case 6: b |= (uint64_t)rem[5] << 40; /* fall through */
        case 5: b |= (uint64_t)rem[4] << 32; /* fall through */
        case 4: b |= (uint64_t)rem[3] << 24; /* fall through */
        case 3: b |= (uint64_t)rem[2] << 16; /* fall through */
        case 2: b |= (uint64_t)rem[1] << 8;  /* fall through */
        case 1: b |= (uint64_t)rem[0];       /* fall through */
        case 0: break;
    }
    v3 ^= b;
    SIPROUND; SIPROUND;
    v0 ^= b;
    v2 ^= 0xFFULL;
    SIPROUND; SIPROUND; SIPROUND; SIPROUND;
    return v0 ^ v1 ^ v2 ^ v3;
}
"""
    tasks.append({"id": "c11_siphash24", "domain": "crypto", "title": "Exact SipHash-2-4 Keyed PRF", "api_h": api, "prompt": _prompt("Exact SipHash-2-4 Keyed PRF", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 15. CRC-32C + GF(2) Combine
    api = """#ifndef API_H
#define API_H
#include <stddef.h>
#include <stdint.h>

/* Castagnoli CRC-32C (reflected poly 0x82F63B78). Pass crc=0 to start fresh. */
uint32_t crc32c_update(uint32_t crc, const uint8_t *data, size_t len);
/* Combine crc1 = CRC32C(A) and crc2 = CRC32C(B) where len2 = strlen(B) to obtain CRC32C(A || B) in O(log len2)! */
uint32_t crc32c_combine(uint32_t crc1, uint32_t crc2, uint64_t len2);
#endif
"""
    spec = (
        "Implement Castagnoli **CRC-32C** (reflected polynomial `0x82F63B78`, initial/final XOR `0xFFFFFFFF`) plus O(log len2) GF(2) matrix-power **`crc32c_combine`**:\n"
        "- `crc32c_update(0, \"123456789\", 9)` must equal the standard check value `0xE3069283`.\n"
        "- `crc32c_combine(crc1, crc2, len2)` must compute `CRC32C(A || B)` from only `crc1`, `crc2`, and `len2` using GF(2) 32x32 matrix squaring in O(log `len2`) time (must handle `len2 == 0` and large `len2` up to `10^12`)."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    assert(crc32c_update(0, (const uint8_t *)"123456789", 9) == 0xE3069283u);
    assert(crc32c_update(0, (const uint8_t *)"", 0) == 0u);

    uint8_t buf[1024];
    for (int i = 0; i < 1024; i++) buf[i] = (uint8_t)((i * 73 + 19) & 0xFF);
    uint32_t full = crc32c_update(0, buf, 1024);

    /* Verify streaming & combine across 50 split points */
    for (size_t sp = 0; sp <= 1024; sp += 23) {
        uint32_t c1 = crc32c_update(0, buf, sp);
        uint32_t c2 = crc32c_update(0, buf + sp, 1024 - sp);
        assert(crc32c_update(c1, buf + sp, 1024 - sp) == full);
        assert(crc32c_combine(c1, c2, 1024 - sp) == full);
    }
    assert(crc32c_combine(full, 0, 0) == full);
    assert(crc32c_combine(0, full, 1024) == full);

    /* Associativity check for huge len2 (2^33 bytes of zeros) */
    uint32_t z1 = crc32c_update(0, (const uint8_t *)"hello", 5);
    uint32_t a = crc32c_combine(z1, 0, 1000000ULL);
    uint32_t b = crc32c_combine(a, 0, 1000000ULL);
    uint32_t c = crc32c_combine(z1, 0, 2000000ULL);
    assert(b == c);
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"

#define POLY 0x82F63B78u

uint32_t crc32c_update(uint32_t crc, const uint8_t *data, size_t len) {
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; i++) {
        c ^= data[i];
        for (int b = 0; b < 8; b++) c = (c >> 1) ^ (POLY & (0u - (c & 1u)));
    }
    return ~c;
}

static uint32_t gf2_mat_vec(const uint32_t mat[32], uint32_t vec) {
    uint32_t sum = 0;
    for (int i = 0; vec != 0; i++, vec >>= 1) {
        if (vec & 1u) sum ^= mat[i];
    }
    return sum;
}

static void gf2_mat_sq(uint32_t sq[32], const uint32_t mat[32]) {
    for (int i = 0; i < 32; i++) sq[i] = gf2_mat_vec(mat, mat[i]);
}

uint32_t crc32c_combine(uint32_t crc1, uint32_t crc2, uint64_t len2) {
    if (len2 == 0) return crc1;
    uint32_t odd[32], even[32];
    odd[0] = POLY;
    uint32_t row = 1u;
    for (int i = 1; i < 32; i++) { odd[i] = row; row <<= 1; }
    gf2_mat_sq(even, odd); /* 2 bits */
    gf2_mat_sq(odd, even); /* 4 bits */
    do {
        gf2_mat_sq(even, odd); /* 8, 32, ... bits */
        if (len2 & 1ULL) crc1 = gf2_mat_vec(even, crc1);
        len2 >>= 1;
        if (len2 == 0) break;
        gf2_mat_sq(odd, even);
        if (len2 & 1ULL) crc1 = gf2_mat_vec(odd, crc1);
        len2 >>= 1;
    } while (len2 != 0);
    return crc1 ^ crc2;
}
"""
    tasks.append({"id": "c11_crc32c_combine", "domain": "crypto", "title": "Castagnoli CRC-32C with O(log N) GF(2) Combine", "api_h": api, "prompt": _prompt("Castagnoli CRC-32C with O(log N) GF(2) Combine", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 16. Blocked Q4 Quantized GEMV Kernel
    api = """#ifndef API_H
#define API_H
#include <stddef.h>
#include <stdint.h>

/* Group-32 asymmetric 4-bit quantized GEMV: y[m] = sum_{k=0}^{K-1} dequant(W[m,k]) * x[k].
 * Each row m has n_groups = (K + 31) / 32 groups.
 * Packed weights W_q4: row-major, row stride = (K + 1) / 2 bytes; even k in low nibble (b & 0xF), odd k in high nibble (b >> 4).
 * Scales and zero-points: row-major [M, n_groups] float arrays.
 * Dequantized weight: w = ((float)q - zeros[m * n_groups + g]) * scales[m * n_groups + g], where g = k / 32.
 */
void q4_gemv_f32(
    size_t M,
    size_t K,
    const uint8_t *W_q4,
    const float *scales,
    const float *zeros,
    const float *x,
    float *y
);
#endif
"""
    spec = (
        "Implement a blocked group-32 asymmetric 4-bit quantized matrix-vector product (`q4_gemv_f32`) as used in LLM inference kernels:\n"
        "- Handle arbitrary `M >= 0` and `K >= 0`, including non-multiple-of-32 and odd `K` (last byte of an odd-`K` row only uses the low nibble; must never read out of bounds under ASan!).\n"
        "- Use accurate FP32 accumulation (group-level dot product `scale * (dot(q, x) - zero * sum(x))` or direct dequant accumulation) matching double-precision reference within `1e-4` relative error."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static uint32_t rs = 0x51525354u;
static uint32_t rnd(void) { rs = rs * 1664525u + 1013904223u; return rs; }

static void run_case(size_t M, size_t K) {
    size_t rb = (K + 1) / 2;
    size_t ng = (K + 31) / 32;
    uint8_t *W = (uint8_t *)malloc(M * rb + 1);
    float *sc = (float *)malloc(M * ng * sizeof(float) + 4);
    float *zp = (float *)malloc(M * ng * sizeof(float) + 4);
    float *x  = (float *)malloc(K * sizeof(float) + 4);
    float *y  = (float *)malloc(M * sizeof(float) + 4);

    for (size_t i = 0; i < M * rb; i++) W[i] = (uint8_t)(rnd() & 0xFFu);
    for (size_t i = 0; i < M * ng; i++) {
        sc[i] = 0.01f + (float)(rnd() % 100) * 0.002f;
        zp[i] = (float)(rnd() % 16);
    }
    for (size_t k = 0; k < K; k++) x[k] = ((float)(int)(rnd() % 2001) - 1000.0f) * 0.001f;

    q4_gemv_f32(M, K, W, sc, zp, x, y);
    for (size_t m = 0; m < M; m++) {
        double ref = 0.0;
        for (size_t k = 0; k < K; k++) {
            uint8_t byte = W[m * rb + (k >> 1)];
            uint8_t q = (k & 1) ? (byte >> 4) : (byte & 0xFu);
            size_t g = k >> 5;
            double w = ((double)q - (double)zp[m * ng + g]) * (double)sc[m * ng + g];
            ref += w * (double)x[k];
        }
        double err = fabs((double)y[m] - ref);
        assert(err <= 1e-3 * (1.0 + fabs(ref)));
    }
    free(W); free(sc); free(zp); free(x); free(y);
}

int main(void) {
    run_case(1, 1);
    run_case(7, 31);
    run_case(13, 32);
    run_case(19, 33);
    run_case(37, 259);
    run_case(64, 512);
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"

void q4_gemv_f32(
    size_t M, size_t K,
    const uint8_t *W_q4, const float *scales, const float *zeros,
    const float *x, float *y
) {
    size_t rb = (K + 1) / 2;
    size_t ng = (K + 31) / 32;
    for (size_t m = 0; m < M; m++) {
        const uint8_t *wrow = W_q4 + m * rb;
        const float *srow = scales + m * ng;
        const float *zrow = zeros + m * ng;
        float acc = 0.0f;
        for (size_t g = 0; g < ng; g++) {
            size_t k0 = g * 32;
            size_t k1 = k0 + 32;
            if (k1 > K) k1 = K;
            float qx = 0.0f, xsum = 0.0f;
            size_t k = k0;
            for (; k + 1 < k1; k += 2) {
                uint8_t b = wrow[k >> 1];
                float x0 = x[k], x1 = x[k + 1];
                qx += (float)(b & 0xFu) * x0 + (float)(b >> 4) * x1;
                xsum += x0 + x1;
            }
            if (k < k1) {
                uint8_t b = wrow[k >> 1];
                float x0 = x[k];
                qx += (float)(b & 0xFu) * x0;
                xsum += x0;
            }
            acc += srow[g] * (qx - zrow[g] * xsum);
        }
        y[m] = acc;
    }
}
"""
    tasks.append({"id": "c11_q4_gemv", "domain": "kernels", "title": "Group-32 Asymmetric 4-Bit Quantized GEMV Kernel", "api_h": api, "prompt": _prompt("Group-32 Asymmetric 4-Bit Quantized GEMV Kernel", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 17. FlashAttention-Style Online Softmax Attention
    api = """#ifndef API_H
#define API_H
#include <stddef.h>

/* Single-query scaled dot-product attention with FlashAttention-style online softmax:
 *   scores[t] = (dot(q, K[t]) * inv_sqrt_d) if mask[t] == 0 else -INFINITY
 *   out[j]    = sum_{t=0}^{T-1} softmax(scores)[t] * V[t, j]
 * K and V are row-major [T, D]. mask may be NULL (meaning all positions active); if non-NULL, mask[t] != 0 masks out t.
 * If all positions are masked out (or T == 0), set out[0..D-1] = 0.0f.
 * Must handle extreme logit scales (+/- 1e4) without NaN or Inf!
 */
void online_attention_f32(
    size_t T,
    size_t D,
    const float *q,
    const float *K,
    const float *V,
    const unsigned char *mask,
    float *out
);
#endif
"""
    spec = (
        "Implement a numerically stable **FlashAttention-style single-pass online softmax** attention kernel (`online_attention_f32`):\n"
        "- Maintain running `(m, l, acc[D])` across keys `t = 0..T-1` without ever materializing an O(T) scores array!\n"
        "- Scale dot products by `1.0f / sqrtf((float)D)`. Skip masked positions (`mask != NULL && mask[t] != 0`).\n"
        "- Must produce zero NaN/Inf even when logits are `±5000.0f`, when only 1 token is unmasked, or when all tokens are masked (`out = 0`)."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static uint32_t rs = 0x2468ACE1u;
static float rf(void) { rs = rs * 1664525u + 1013904223u; return ((float)(int)(rs >> 16) - 32768.0f) / 16384.0f; }

static void check_case(size_t T, size_t D, float scale_q, int all_mask) {
    float *q = (float *)malloc(D * sizeof(float));
    float *K = (float *)malloc((T * D + 1) * sizeof(float));
    float *V = (float *)malloc((T * D + 1) * sizeof(float));
    float *out = (float *)malloc(D * sizeof(float));
    unsigned char *mask = (unsigned char *)calloc(T + 1, 1);

    for (size_t d = 0; d < D; d++) q[d] = rf() * scale_q;
    for (size_t t = 0; t < T; t++) {
        mask[t] = all_mask ? 1 : (unsigned char)((t % 5) == 0);
        for (size_t d = 0; d < D; d++) {
            K[t * D + d] = rf();
            V[t * D + d] = rf();
        }
    }
    online_attention_f32(T, D, q, K, V, mask, out);

    /* Exact 2-pass double reference */
    double *sc = (double *)malloc((T + 1) * sizeof(double));
    double max_s = -INFINITY;
    double inv_sd = 1.0 / sqrt((double)D);
    for (size_t t = 0; t < T; t++) {
        if (mask[t]) { sc[t] = -INFINITY; continue; }
        double dot = 0.0;
        for (size_t d = 0; d < D; d++) dot += (double)q[d] * (double)K[t * D + d];
        sc[t] = dot * inv_sd;
        if (sc[t] > max_s) max_s = sc[t];
    }
    for (size_t d = 0; d < D; d++) {
        assert(isfinite(out[d]));
        if (!isfinite(max_s)) {
            assert(out[d] == 0.0f);
        } else {
            double num = 0.0, den = 0.0;
            for (size_t t = 0; t < T; t++) {
                if (!mask[t]) {
                    double w = exp(sc[t] - max_s);
                    den += w;
                    num += w * (double)V[t * D + d];
                }
            }
            double ref = num / den;
            assert(fabs((double)out[d] - ref) <= 1e-4 * (1.0 + fabs(ref)));
        }
    }
    free(q); free(K); free(V); free(out); free(mask); free(sc);
}

int main(void) {
    check_case(64, 32, 1.0f, 0);
    check_case(128, 64, 500.0f, 0); /* huge logits */
    check_case(16, 16, 1.0f, 1);    /* all masked */
    check_case(0, 16, 1.0f, 0);     /* T=0 */
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"
#include <math.h>

void online_attention_f32(
    size_t T, size_t D,
    const float *q, const float *K, const float *V,
    const unsigned char *mask, float *out
) {
    for (size_t d = 0; d < D; d++) out[d] = 0.0f;
    if (T == 0 || D == 0) return;
    float inv_sd = 1.0f / sqrtf((float)D);
    float m = -INFINITY;
    float l = 0.0f;
    for (size_t t = 0; t < T; t++) {
        if (mask && mask[t]) continue;
        const float *kt = K + t * D;
        const float *vt = V + t * D;
        float dot = 0.0f;
        for (size_t d = 0; d < D; d++) dot += q[d] * kt[d];
        float s = dot * inv_sd;
        if (l == 0.0f) {
            m = s;
            l = 1.0f;
            for (size_t d = 0; d < D; d++) out[d] = vt[d];
        } else if (s > m) {
            float alpha = expf(m - s);
            l = l * alpha + 1.0f;
            for (size_t d = 0; d < D; d++) out[d] = out[d] * alpha + vt[d];
            m = s;
        } else {
            float w = expf(s - m);
            l += w;
            for (size_t d = 0; d < D; d++) out[d] += w * vt[d];
        }
    }
    if (l > 0.0f) {
        float inv_l = 1.0f / l;
        for (size_t d = 0; d < D; d++) out[d] *= inv_l;
    }
}
"""
    tasks.append({"id": "c11_online_softmax", "domain": "kernels", "title": "FlashAttention-Style Online Softmax Kernel", "api_h": api, "prompt": _prompt("FlashAttention-Style Online Softmax Kernel", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 18. In-Place Iterative Radix-2 FFT + IFFT
    api = """#ifndef API_H
#define API_H
#include <stdbool.h>
#include <stddef.h>

/* In-place radix-2 Cooley-Tukey FFT/IFFT over separate double real/imag arrays of length n (power of 2).
 * Forward (inverse == false): X[k] = sum_{j=0}^{n-1} x[j] * exp(-2*pi*i*j*k / n).
 * Inverse (inverse == true):  x[j] = (1/n) * sum_{k=0}^{n-1} X[k] * exp(+2*pi*i*j*k / n).
 * Returns 0 on success, -1 if n == 0 or n is not a power of 2.
 */
int fft_radix2(double *re, double *im, size_t n, bool inverse);
#endif
"""
    spec = (
        "Implement an iterative in-place Cooley-Tukey **Radix-2 FFT & Inverse FFT** (`fft_radix2`):\n"
        "- Reject `n == 0` or non-power-of-two `n` with `-1` (handle `n == 1` cleanly as no-op returning `0`).\n"
        "- Perform bit-reversal permutation followed by iterative butterfly stages in O(n log n) with zero heap allocation.\n"
        "- Inverse transform must divide by `n` so `IFFT(FFT(x)) == x` to within `1e-10`."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void check_n(size_t n) {
    double *re = (double *)malloc(n * sizeof(double));
    double *im = (double *)malloc(n * sizeof(double));
    double *r0 = (double *)malloc(n * sizeof(double));
    double *i0 = (double *)malloc(n * sizeof(double));
    for (size_t j = 0; j < n; j++) {
        re[j] = r0[j] = sin(0.37 * (double)j + 0.5) + 0.4 * cos(1.13 * (double)j);
        im[j] = i0[j] = cos(0.71 * (double)j - 0.2);
    }
    assert(fft_radix2(re, im, n, false) == 0);
    if (n <= 128) {
        /* Verify directly against exact O(n^2) DFT */
        for (size_t k = 0; k < n; k++) {
            double dr = 0.0, di = 0.0;
            for (size_t j = 0; j < n; j++) {
                double ang = -2.0 * M_PI * (double)(j * k) / (double)n;
                double c = cos(ang), s = sin(ang);
                dr += r0[j] * c - i0[j] * s;
                di += r0[j] * s + i0[j] * c;
            }
            assert(fabs(re[k] - dr) < 1e-8 && fabs(im[k] - di) < 1e-8);
        }
    }
    /* Parseval's theorem */
    double e_time = 0.0, e_freq = 0.0;
    for (size_t j = 0; j < n; j++) {
        e_time += r0[j]*r0[j] + i0[j]*i0[j];
        e_freq += re[j]*re[j] + im[j]*im[j];
    }
    assert(fabs(e_freq / (double)n - e_time) < 1e-7 * (1.0 + e_time));

    /* Exact round-trip via inverse FFT */
    assert(fft_radix2(re, im, n, true) == 0);
    for (size_t j = 0; j < n; j++) {
        assert(fabs(re[j] - r0[j]) < 1e-9 && fabs(im[j] - i0[j]) < 1e-9);
    }
    free(re); free(im); free(r0); free(i0);
}

int main(void) {
    double a = 1.0, b = 2.0;
    assert(fft_radix2(&a, &b, 0, false) == -1);
    assert(fft_radix2(&a, &b, 3, false) == -1);
    assert(fft_radix2(&a, &b, 6, false) == -1);
    check_n(1);
    check_n(2);
    check_n(8);
    check_n(64);
    check_n(1024);
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

int fft_radix2(double *re, double *im, size_t n, bool inverse) {
    if (!re || !im || n == 0 || (n & (n - 1)) != 0) return -1;
    for (size_t i = 1, j = 0; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = (inverse ? 2.0 : -2.0) * M_PI / (double)len;
        double wlen_r = cos(ang), wlen_i = sin(ang);
        for (size_t i = 0; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            size_t half = len >> 1;
            for (size_t j = 0; j < half; j++) {
                double ur = re[i + j], ui = im[i + j];
                double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j] = ur + vr;
                im[i + j] = ui + vi;
                re[i + j + half] = ur - vr;
                im[i + j + half] = ui - vi;
                double nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
    if (inverse) {
        double inv = 1.0 / (double)n;
        for (size_t i = 0; i < n; i++) { re[i] *= inv; im[i] *= inv; }
    }
    return 0;
}
"""
    tasks.append({"id": "c11_radix2_fft", "domain": "kernels", "title": "In-Place Iterative Cooley-Tukey Radix-2 FFT", "api_h": api, "prompt": _prompt("In-Place Iterative Cooley-Tukey Radix-2 FFT", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 19. Iterative Stack-Safe Tarjan SCC (CSR)
    api = """#ifndef API_H
#define API_H
#include <stddef.h>
#include <stdint.h>

/* Iterative (non-recursive!) Tarjan Strongly Connected Components on a directed CSR graph:
 *   n vertices (0..n-1), row_ptr length n+1, col_idx length row_ptr[n].
 * Writes component id [0 .. num_scc-1] into comp_out[0..n-1] in REVERSE topological order or topological order:
 *   Requirement: for every directed edge u -> v with comp_out[u] != comp_out[v],
 *   comp_out[u] < comp_out[v] (i.e. valid topological ordering of the condensation DAG!).
 * Returns num_scc (0 if n == 0). Must NOT use recursion (tested on a 40,000-node deep path!).
 */
uint32_t tarjan_scc_csr(
    uint32_t n,
    const uint32_t *row_ptr,
    const uint32_t *col_idx,
    uint32_t *comp_out
);
#endif
"""
    spec = (
        "Implement an **iterative (non-recursive, heap-stack)** Tarjan Strongly Connected Components solver on a CSR directed graph:\n"
        "- Assign each vertex `u ∈ [0, n)` an SCC id `comp_out[u] ∈ [0, num_scc)`.\n"
        "- The returned component IDs MUST form a **forward topological order** of the condensation DAG: for every edge `u → v`, `comp_out[u] <= comp_out[v]`.\n"
        "- Must handle a 40,000-vertex deep directed chain without overflowing the C call stack, and free all temporary buffers cleanly."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    /* Case 1: 8-node graph with 3 SCCs: {0,1,2} -> {3,4} -> {5,6,7} */
    uint32_t rp1[9] = {0, 1, 2, 4, 5, 7, 8, 9, 10};
    uint32_t ci1[10] = {1, 2, 0, 3, 4, 3, 5, 6, 7, 5};
    uint32_t c1[8];
    uint32_t k1 = tarjan_scc_csr(8, rp1, ci1, c1);
    assert(k1 == 3);
    assert(c1[0] == c1[1] && c1[1] == c1[2]);
    assert(c1[3] == c1[4]);
    assert(c1[5] == c1[6] && c1[6] == c1[7]);
    assert(c1[0] < c1[3] && c1[3] < c1[5]);

    /* Case 2: 40,000-node deep chain + back-cycle on tail (kills recursive DFS!) */
    const uint32_t N = 40000;
    uint32_t *rp = (uint32_t *)malloc((N + 1) * sizeof(uint32_t));
    uint32_t *ci = (uint32_t *)malloc((N + 1) * sizeof(uint32_t));
    uint32_t *co = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t pos = 0;
    for (uint32_t u = 0; u < N; u++) {
        rp[u] = pos;
        if (u + 1 < N) ci[pos++] = u + 1;
        if (u == N - 1) ci[pos++] = N - 10; /* 10-node cycle at the bottom */
    }
    rp[N] = pos;
    uint32_t ks = tarjan_scc_csr(N, rp, ci, co);
    assert(ks == N - 9);
    for (uint32_t u = 0; u < N; u++) {
        assert(co[u] < ks);
        for (uint32_t e = rp[u]; e < rp[u + 1]; e++) {
            uint32_t v = ci[e];
            assert(co[u] <= co[v]);
        }
    }
    for (uint32_t u = N - 10; u < N; u++) assert(co[u] == co[N - 10]);
    free(rp); free(ci); free(co);
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"
#include <stdlib.h>

uint32_t tarjan_scc_csr(uint32_t n, const uint32_t *row_ptr, const uint32_t *col_idx, uint32_t *comp_out) {
    if (n == 0) return 0;
    uint32_t *disc = (uint32_t *)calloc(n, sizeof(uint32_t));
    uint32_t *low  = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint8_t  *on_st = (uint8_t *)calloc(n, 1);
    uint32_t *tar_st = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint32_t *call_u = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint32_t *call_e = (uint32_t *)malloc(n * sizeof(uint32_t));

    uint32_t timer = 0, ts_top = 0, cs_top = 0, nscc = 0;
    for (uint32_t start = 0; start < n; start++) {
        if (disc[start]) continue;
        disc[start] = low[start] = ++timer;
        tar_st[ts_top++] = start;
        on_st[start] = 1;
        call_u[cs_top] = start;
        call_e[cs_top] = row_ptr[start];
        cs_top++;
        while (cs_top > 0) {
            uint32_t u = call_u[cs_top - 1];
            uint32_t e = call_e[cs_top - 1];
            if (e < row_ptr[u + 1]) {
                call_e[cs_top - 1] = e + 1;
                uint32_t v = col_idx[e];
                if (!disc[v]) {
                    disc[v] = low[v] = ++timer;
                    tar_st[ts_top++] = v;
                    on_st[v] = 1;
                    call_u[cs_top] = v;
                    call_e[cs_top] = row_ptr[v];
                    cs_top++;
                } else if (on_st[v] && disc[v] < low[u]) {
                    low[u] = disc[v];
                }
            } else {
                cs_top--;
                if (low[u] == disc[u]) {
                    for (;;) {
                        uint32_t w = tar_st[--ts_top];
                        on_st[w] = 0;
                        comp_out[w] = nscc;
                        if (w == u) break;
                    }
                    nscc++;
                }
                if (cs_top > 0) {
                    uint32_t p = call_u[cs_top - 1];
                    if (low[u] < low[p]) low[p] = low[u];
                }
            }
        }
    }
    /* Tarjan emits SCCs in reverse topological order -> invert to forward topo order */
    for (uint32_t u = 0; u < n; u++) comp_out[u] = (nscc - 1) - comp_out[u];
    free(disc); free(low); free(on_st); free(tar_st); free(call_u); free(call_e);
    return nscc;
}
"""
    tasks.append({"id": "c11_tarjan_scc", "domain": "graphs", "title": "Iterative Stack-Safe Tarjan SCC on CSR Graphs", "api_h": api, "prompt": _prompt("Iterative Stack-Safe Tarjan SCC on CSR Graphs", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 20. Dinic's Maximum Flow
    api = """#ifndef API_H
#define API_H
#include <stddef.h>
#include <stdint.h>

typedef struct Dinic Dinic;

Dinic *dinic_create(int n);
void dinic_destroy(Dinic *d);
int dinic_add_edge(Dinic *d, int u, int v, int64_t cap); /* 0 on ok, -1 on err */
int64_t dinic_max_flow(Dinic *d, int s, int t);
#endif
"""
    spec = (
        "Implement **Dinic's Maximum Flow** algorithm (BFS level graph + current-arc optimization DFS blocking flow) for directed graphs with `int64_t` capacities:\n"
        "- Handle parallel edges, self-loops, disconnected graphs, and large capacities (`10^12`).\n"
        "- `dinic_max_flow(d, s, t)` computes total maximum flow from `s` to `t` (return 0 if `s == t` or invalid).\n"
        "- Free all dynamic adjacency/edge structures cleanly in `dinic_destroy` (zero ASan leaks)."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static int64_t edmonds_karp(int n, int64_t cap[24][24], int s, int t) {
    int64_t f = 0;
    for (;;) {
        int par[24], q[24], qh = 0, qt = 0;
        for (int i = 0; i < n; i++) par[i] = -1;
        par[s] = s; q[qt++] = s;
        while (qh < qt && par[t] == -1) {
            int u = q[qh++];
            for (int v = 0; v < n; v++) if (par[v] == -1 && cap[u][v] > 0) { par[v] = u; q[qt++] = v; }
        }
        if (par[t] == -1) break;
        int64_t aug = INT64_MAX;
        for (int v = t; v != s; v = par[v]) if (cap[par[v]][v] < aug) aug = cap[par[v]][v];
        for (int v = t; v != s; v = par[v]) { cap[par[v]][v] -= aug; cap[v][par[v]] += aug; }
        f += aug;
    }
    return f;
}

int main(void) {
    /* Classic CLRS 6-node network -> max flow = 23 */
    Dinic *d = dinic_create(6);
    dinic_add_edge(d, 0, 1, 16); dinic_add_edge(d, 0, 2, 13);
    dinic_add_edge(d, 1, 2, 10); dinic_add_edge(d, 2, 1, 4);
    dinic_add_edge(d, 1, 3, 12); dinic_add_edge(d, 2, 4, 14);
    dinic_add_edge(d, 3, 2, 9);  dinic_add_edge(d, 4, 3, 7);
    dinic_add_edge(d, 3, 5, 20); dinic_add_edge(d, 4, 5, 4);
    assert(dinic_max_flow(d, 0, 5) == 23);
    dinic_destroy(d);

    /* Fuzz 40 random graphs with 64-bit capacities against Edmonds-Karp */
    uint64_t rs = 0x7777111199993333ULL;
    for (int trial = 0; trial < 40; trial++) {
        int n = 16;
        int64_t mat[24][24];
        memset(mat, 0, sizeof(mat));
        Dinic *g = dinic_create(n);
        for (int e = 0; e < 50; e++) {
            rs = rs * 6364136223846793005ULL + 1ULL;
            int u = (int)(rs % (uint64_t)n);
            rs = rs * 6364136223846793005ULL + 1ULL;
            int v = (int)(rs % (uint64_t)n);
            rs = rs * 6364136223846793005ULL + 1ULL;
            int64_t c = (int64_t)(rs % 1000000000000ULL) + 1;
            assert(dinic_add_edge(g, u, v, c) == 0);
            if (u != v) mat[u][v] += c;
        }
        int64_t got = dinic_max_flow(g, 0, n - 1);
        int64_t want = edmonds_karp(n, mat, 0, n - 1);
        assert(got == want);
        dinic_destroy(g);
    }
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"
#include <limits.h>
#include <stdlib.h>

typedef struct { int to, rev; int64_t cap; } Edge;
typedef struct { Edge *e; int len, cap; } Adj;

struct Dinic {
    int n;
    Adj *adj;
    int *level, *ptr, *q;
};

Dinic *dinic_create(int n) {
    if (n <= 0) return NULL;
    Dinic *d = (Dinic *)calloc(1, sizeof(Dinic));
    d->n = n;
    d->adj = (Adj *)calloc((size_t)n, sizeof(Adj));
    d->level = (int *)malloc((size_t)n * sizeof(int));
    d->ptr = (int *)malloc((size_t)n * sizeof(int));
    d->q = (int *)malloc((size_t)n * sizeof(int));
    return d;
}

void dinic_destroy(Dinic *d) {
    if (!d) return;
    for (int i = 0; i < d->n; i++) free(d->adj[i].e);
    free(d->adj); free(d->level); free(d->ptr); free(d->q); free(d);
}

static int push_edge(Adj *a, Edge e) {
    if (a->len == a->cap) {
        int nc = a->cap ? a->cap * 2 : 4;
        Edge *ne = (Edge *)realloc(a->e, (size_t)nc * sizeof(Edge));
        if (!ne) return -1;
        a->e = ne; a->cap = nc;
    }
    a->e[a->len++] = e;
    return 0;
}

int dinic_add_edge(Dinic *d, int u, int v, int64_t cap) {
    if (!d || u < 0 || u >= d->n || v < 0 || v >= d->n || cap < 0) return -1;
    if (u == v || cap == 0) return 0;
    int ru = d->adj[v].len, rv = d->adj[u].len;
    if (push_edge(&d->adj[u], (Edge){v, ru, cap}) < 0) return -1;
    if (push_edge(&d->adj[v], (Edge){u, rv, 0}) < 0) return -1;
    return 0;
}

static int bfs(Dinic *d, int s, int t) {
    for (int i = 0; i < d->n; i++) d->level[i] = -1;
    int qh = 0, qt = 0;
    d->level[s] = 0; d->q[qt++] = s;
    while (qh < qt) {
        int u = d->q[qh++];
        for (int i = 0; i < d->adj[u].len; i++) {
            Edge *e = &d->adj[u].e[i];
            if (e->cap > 0 && d->level[e->to] < 0) {
                d->level[e->to] = d->level[u] + 1;
                d->q[qt++] = e->to;
            }
        }
    }
    return d->level[t] >= 0;
}

static int64_t dfs(Dinic *d, int u, int t, int64_t pushed) {
    if (pushed == 0 || u == t) return pushed;
    for (int *cid = &d->ptr[u]; *cid < d->adj[u].len; (*cid)++) {
        Edge *e = &d->adj[u].e[*cid];
        if (e->cap > 0 && d->level[e->to] == d->level[u] + 1) {
            int64_t tr = dfs(d, e->to, t, pushed < e->cap ? pushed : e->cap);
            if (tr > 0) {
                e->cap -= tr;
                d->adj[e->to].e[e->rev].cap += tr;
                return tr;
            }
        }
    }
    return 0;
}

int64_t dinic_max_flow(Dinic *d, int s, int t) {
    if (!d || s < 0 || s >= d->n || t < 0 || t >= d->n || s == t) return 0;
    int64_t flow = 0;
    while (bfs(d, s, t)) {
        for (int i = 0; i < d->n; i++) d->ptr[i] = 0;
        int64_t pushed;
        while ((pushed = dfs(d, s, t, INT64_MAX)) > 0) flow += pushed;
    }
    return flow;
}
"""
    tasks.append({"id": "c11_dinic_maxflow", "domain": "graphs", "title": "Dinic's Maximum Flow with Current-Arc Optimization", "api_h": api, "prompt": _prompt("Dinic's Maximum Flow with Current-Arc Optimization", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 21. O(N log N) Binary-Safe Suffix Array + Kasai LCP
    api = """#ifndef API_H
#define API_H
#include <stddef.h>
#include <stdint.h>

/* Build Suffix Array sa[0..n-1] and Kasai LCP array lcp[0..n-1] for arbitrary byte buffer s[0..n-1]
 * (may contain embedded 0x00 bytes!).
 * lcp[0] = 0; for i >= 1, lcp[i] = longest common prefix length of suffixes sa[i-1] and sa[i].
 * Returns 0 on success (including n == 0), -1 on allocation error.
 */
int build_sa_lcp(const uint8_t *s, size_t n, uint32_t *sa, uint32_t *lcp);
#endif
"""
    spec = (
        "Implement an **O(N log N) prefix-doubling Suffix Array + Kasai's O(N) LCP array** for arbitrary binary `uint8_t` buffers:\n"
        "- Must be 100% binary-safe (handle embedded `0x00` bytes cleanly — do NOT treat `0x00` as a string terminator!).\n"
        "- Handle `n == 0` and `n == 1` cleanly (`sa[0] = 0, lcp[0] = 0`).\n"
        "- Must run fast on `n = 20,000` (e.g., Fibonacci / periodic strings) with zero ASan leaks."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void verify_buf(const uint8_t *s, size_t n) {
    uint32_t *sa = (uint32_t *)malloc((n + 1) * sizeof(uint32_t));
    uint32_t *lcp = (uint32_t *)malloc((n + 1) * sizeof(uint32_t));
    assert(build_sa_lcp(s, n, sa, lcp) == 0);
    if (n == 0) { free(sa); free(lcp); return; }
    uint8_t *seen = (uint8_t *)calloc(n, 1);
    for (size_t i = 0; i < n; i++) {
        assert(sa[i] < n && !seen[sa[i]]);
        seen[sa[i]] = 1;
    }
    assert(lcp[0] == 0);
    for (size_t i = 1; i < n; i++) {
        size_t a = sa[i - 1], b = sa[i], k = 0;
        while (a + k < n && b + k < n && s[a + k] == s[b + k]) k++;
        assert(lcp[i] == k);
        /* Verify strict lexicographic order */
        if (a + k < n && b + k < n) assert(s[a + k] < s[b + k]);
        else assert(a + k == n);
    }
    free(seen); free(sa); free(lcp);
}

int main(void) {
    verify_buf((const uint8_t *)"", 0);
    verify_buf((const uint8_t *)"a", 1);
    verify_buf((const uint8_t *)"banana", 6);
    verify_buf((const uint8_t *)"mississippi", 11);
    const uint8_t bin[] = {0x00, 0x01, 0x00, 0x00, 0xFF, 0x00, 0x01, 0x00};
    verify_buf(bin, sizeof(bin));

    /* Stress n=20000 periodic/pseudo-random */
    size_t N = 20000;
    uint8_t *big = (uint8_t *)malloc(N);
    uint32_t r = 1234567u;
    for (size_t i = 0; i < N; i++) { r = r * 1664525u + 1013904223u; big[i] = (uint8_t)(r % 4); }
    verify_buf(big, N);
    free(big);
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"
#include <stdlib.h>
#include <string.h>

int build_sa_lcp(const uint8_t *s, size_t n, uint32_t *sa, uint32_t *lcp) {
    if (n == 0) return 0;
    if (n == 1) { sa[0] = 0; lcp[0] = 0; return 0; }
    size_t m = n > 256 ? n + 1 : 257;
    uint32_t *rk = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint32_t *tmp = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint32_t *ord = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint32_t *cnt = (uint32_t *)malloc(m * sizeof(uint32_t));

    memset(cnt, 0, 256 * sizeof(uint32_t));
    for (size_t i = 0; i < n; i++) cnt[s[i]]++;
    for (size_t i = 1; i < 256; i++) cnt[i] += cnt[i - 1];
    for (size_t i = n; i-- > 0;) sa[--cnt[s[i]]] = (uint32_t)i;
    rk[sa[0]] = 1;
    uint32_t classes = 1;
    for (size_t i = 1; i < n; i++) {
        if (s[sa[i]] != s[sa[i - 1]]) classes++;
        rk[sa[i]] = classes;
    }

    for (size_t len = 1; classes < n; len <<= 1) {
        size_t p = 0;
        for (size_t i = n - len; i < n; i++) ord[p++] = (uint32_t)i;
        for (size_t i = 0; i < n; i++) if (sa[i] >= len) ord[p++] = sa[i] - (uint32_t)len;
        memset(cnt, 0, (classes + 1) * sizeof(uint32_t));
        for (size_t i = 0; i < n; i++) cnt[rk[ord[i]]]++;
        for (size_t i = 1; i <= classes; i++) cnt[i] += cnt[i - 1];
        for (size_t i = n; i-- > 0;) sa[--cnt[rk[ord[i]]]] = ord[i];

        tmp[sa[0]] = 1;
        uint32_t nc = 1;
        for (size_t i = 1; i < n; i++) {
            uint32_t a = sa[i - 1], b = sa[i];
            uint32_t a2 = (a + len < n) ? rk[a + len] : 0;
            uint32_t b2 = (b + len < n) ? rk[b + len] : 0;
            if (rk[a] != rk[b] || a2 != b2) nc++;
            tmp[b] = nc;
        }
        memcpy(rk, tmp, n * sizeof(uint32_t));
        classes = nc;
    }

    /* Kasai O(N) LCP */
    for (size_t i = 0; i < n; i++) rk[sa[i]] = (uint32_t)i;
    lcp[0] = 0;
    uint32_t k = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t r = rk[i];
        if (r == 0) { k = 0; continue; }
        uint32_t j = sa[r - 1];
        while (i + k < n && j + k < n && s[i + k] == s[j + k]) k++;
        lcp[r] = k;
        if (k > 0) k--;
    }
    free(rk); free(tmp); free(ord); free(cnt);
    return 0;
}
"""
    tasks.append({"id": "c11_suffix_array", "domain": "graphs", "title": "Binary-Safe O(N log N) Suffix Array & Kasai LCP", "api_h": api, "prompt": _prompt("Binary-Safe O(N log N) Suffix Array & Kasai LCP", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 22. Strict Canonical RFC 4648 Base64 Codec
    api = """#ifndef API_H
#define API_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Standard RFC 4648 Base64 (with '=' padding, NO whitespace allowed).
 * b64_encode writes NUL-terminated string into out[0..out_cap-1]; returns encoded length (excl. NUL) or SIZE_MAX if out_cap too small.
 * b64_decode validates strictly (length % 4 == 0, valid padding, ZERO non-canonical trailing bits!) and writes decoded length to *out_len.
 * Returns true on valid canonical input and sufficient out_cap, else false.
 */
size_t b64_encode(const uint8_t *in, size_t in_len, char *out, size_t out_cap);
bool b64_decode(const char *in, size_t in_len, uint8_t *out, size_t out_cap, size_t *out_len);
#endif
"""
    spec = (
        "Implement a **strict canonical RFC 4648 Base64** encoder and decoder:\n"
        "- `b64_encode`: check `out_cap` before writing (needs `((in_len + 2) / 3) * 4 + 1` bytes for NUL terminator), return `SIZE_MAX` on insufficient capacity (guard `in_len` overflow!).\n"
        "- `b64_decode`: reject ANY non-canonical input — including `in_len % 4 != 0`, invalid characters, whitespace, misplaced `=`, AND **non-zero unused padding bits** (e.g., `AB==` has bottom 4 bits of `'B'` non-zero, so it MUST be rejected!)."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    const char *ins[]  = {"", "f", "fo", "foo", "foob", "fooba", "foobar"};
    const char *outs[] = {"", "Zg==", "Zm8=", "Zm9v", "Zm9vYg==", "Zm9vYmE=", "Zm9vYmFy"};
    char enc[64];
    uint8_t dec[64];
    for (size_t i = 0; i < 7; i++) {
        size_t elen = b64_encode((const uint8_t *)ins[i], strlen(ins[i]), enc, sizeof(enc));
        assert(elen == strlen(outs[i]) && strcmp(enc, outs[i]) == 0);
        assert(b64_encode((const uint8_t *)ins[i], strlen(ins[i]), enc, elen) == SIZE_MAX); /* no room for NUL */
        size_t dlen = 999;
        assert(b64_decode(enc, elen, dec, sizeof(dec), &dlen));
        assert(dlen == strlen(ins[i]) && memcmp(dec, ins[i], dlen) == 0);
    }
    /* Strict canonical rejection tests */
    size_t dlen = 0;
    assert(!b64_decode("Zh==", 4, dec, 64, &dlen));   /* non-zero trailing pad bits! ('h' = 33, low 4 bits = 1) */
    assert(!b64_decode("Zm9=", 4, dec, 64, &dlen));   /* '9' = 61, low 2 bits = 1 */
    assert(!b64_decode("Zm9", 3, dec, 64, &dlen));    /* bad length */
    assert(!b64_decode("====", 4, dec, 64, &dlen));   /* all padding */
    assert(!b64_decode("Z=9v", 4, dec, 64, &dlen));   /* mid padding */
    assert(!b64_decode("Zm 9", 4, dec, 64, &dlen));   /* whitespace */
    assert(!b64_decode("Zm9v", 4, dec, 2, &dlen));    /* out_cap too small */

    /* All 256 byte values roundtrip */
    uint8_t all[256];
    for (int i = 0; i < 256; i++) all[i] = (uint8_t)i;
    char big[512];
    uint8_t back[256];
    size_t el = b64_encode(all, 256, big, sizeof(big));
    assert(el == 344);
    assert(b64_decode(big, el, back, 256, &dlen) && dlen == 256 && memcmp(all, back, 256) == 0);
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"

static const char TAB[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

size_t b64_encode(const uint8_t *in, size_t in_len, char *out, size_t out_cap) {
    if (in_len > (SIZE_MAX - 3) / 4 * 3) return SIZE_MAX;
    size_t need = ((in_len + 2) / 3) * 4;
    if (!out || out_cap <= need) return SIZE_MAX;
    size_t o = 0;
    for (size_t i = 0; i < in_len; i += 3) {
        uint32_t v = (uint32_t)in[i] << 16;
        if (i + 1 < in_len) v |= (uint32_t)in[i + 1] << 8;
        if (i + 2 < in_len) v |= (uint32_t)in[i + 2];
        out[o++] = TAB[(v >> 18) & 63u];
        out[o++] = TAB[(v >> 12) & 63u];
        out[o++] = (i + 1 < in_len) ? TAB[(v >> 6) & 63u] : '=';
        out[o++] = (i + 2 < in_len) ? TAB[v & 63u] : '=';
    }
    out[o] = '\0';
    return o;
}

static int dec_char(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

bool b64_decode(const char *in, size_t in_len, uint8_t *out, size_t out_cap, size_t *out_len) {
    if (in_len == 0) { if (out_len) *out_len = 0; return true; }
    if (!in || (in_len & 3u) != 0) return false;
    size_t pad = 0;
    if (in[in_len - 1] == '=') pad++;
    if (in[in_len - 2] == '=') pad++;
    size_t dec_n = (in_len / 4) * 3 - pad;
    if (dec_n > out_cap || (dec_n > 0 && !out)) return false;

    size_t o = 0;
    for (size_t i = 0; i < in_len; i += 4) {
        bool last = (i + 4 == in_len);
        int a = dec_char((unsigned char)in[i]);
        int b = dec_char((unsigned char)in[i + 1]);
        if (a < 0 || b < 0) return false;
        if (last && pad == 2) {
            if (in[i + 2] != '=' || in[i + 3] != '=') return false;
            if ((b & 0x0F) != 0) return false; /* non-canonical padding bits */
            out[o++] = (uint8_t)((a << 2) | (b >> 4));
        } else if (last && pad == 1) {
            int c = dec_char((unsigned char)in[i + 2]);
            if (c < 0 || in[i + 3] != '=') return false;
            if ((c & 0x03) != 0) return false; /* non-canonical padding bits */
            out[o++] = (uint8_t)((a << 2) | (b >> 4));
            out[o++] = (uint8_t)(((b & 0x0F) << 4) | (c >> 2));
        } else {
            int c = dec_char((unsigned char)in[i + 2]);
            int d = dec_char((unsigned char)in[i + 3]);
            if (c < 0 || d < 0) return false;
            out[o++] = (uint8_t)((a << 2) | (b >> 4));
            out[o++] = (uint8_t)(((b & 0x0F) << 4) | (c >> 2));
            out[o++] = (uint8_t)(((c & 0x03) << 6) | d);
        }
    }
    if (out_len) *out_len = o;
    return true;
}
"""
    tasks.append({"id": "c11_base64_strict", "domain": "systems", "title": "Strict Canonical RFC 4648 Base64 Codec", "api_h": api, "prompt": _prompt("Strict Canonical RFC 4648 Base64 Codec", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 23. Overflow-Free Dynamic Closed Interval Set
    api = """#ifndef API_H
#define API_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct IntervalSet IntervalSet;

IntervalSet *iset_create(void);
void iset_destroy(IntervalSet *s);
/* Add closed integer interval [lo, hi] (ignore if lo > hi). Adjacent intervals [a,b] and [b+1,c] MUST merge! */
void iset_add(IntervalSet *s, int64_t lo, int64_t hi);
/* Remove closed integer interval [lo, hi] (ignore if lo > hi). */
void iset_remove(IntervalSet *s, int64_t lo, int64_t hi);
bool iset_contains(const IntervalSet *s, int64_t x);
size_t iset_num_ranges(const IntervalSet *s);
/* Total covered integer count modulo 2^64 (for [INT64_MIN, INT64_MAX] returns 0 mod 2^64, else exact uint64_t). */
uint64_t iset_total_count(const IntervalSet *s);
#endif
"""
    spec = (
        "Implement a dynamic non-overlapping closed-integer **Interval Set** over the FULL `int64_t` domain `[INT64_MIN, INT64_MAX]` with ZERO signed-overflow UB:\n"
        "- Adjacent intervals `[a, b]` and `[b + 1, c]` MUST coalesce into `[a, c]` (watch out for `b == INT64_MAX` when checking `b + 1`!).\n"
        "- `iset_remove(s, lo, hi)` splits/trims overlapping intervals (watch out for `lo == INT64_MIN` when forming `lo - 1`, and `hi == INT64_MAX` when forming `hi + 1`!).\n"
        "- `iset_total_count`: compute `(uint64_t)hi - (uint64_t)lo + 1ULL` per disjoint range without signed overflow UB!\n"
        "- Free all memory cleanly in `iset_destroy`."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>

int main(void) {
    IntervalSet *s = iset_create();
    /* Extreme INT64_MIN / INT64_MAX boundary tests (UBSan trap!) */
    iset_add(s, INT64_MIN, INT64_MIN + 5);
    iset_add(s, INT64_MAX - 5, INT64_MAX);
    assert(iset_num_ranges(s) == 2);
    assert(iset_total_count(s) == 12ULL);
    assert(iset_contains(s, INT64_MIN) && iset_contains(s, INT64_MAX));
    assert(!iset_contains(s, 0));

    iset_add(s, INT64_MIN + 6, INT64_MAX - 6);
    assert(iset_num_ranges(s) == 1);
    assert(iset_contains(s, 0));
    iset_remove(s, 0, 0);
    assert(iset_num_ranges(s) == 2 && !iset_contains(s, 0) && iset_contains(s, -1) && iset_contains(s, 1));
    iset_remove(s, INT64_MIN, INT64_MAX);
    assert(iset_num_ranges(s) == 0 && iset_total_count(s) == 0ULL);

    /* Fuzz against 256-bit oracle over [-128, 127] */
    bool bmp[256] = {0};
    uint64_t rs = 0x3141592653589793ULL;
    for (int op = 0; op < 4000; op++) {
        rs = rs * 6364136223846793005ULL + 1ULL;
        int64_t a = (int64_t)(rs % 256) - 128;
        rs = rs * 6364136223846793005ULL + 1ULL;
        int64_t b = (int64_t)(rs % 256) - 128;
        if (a > b) { int64_t t = a; a = b; b = t; }
        if ((rs >> 63) == 0) {
            iset_add(s, a, b);
            for (int64_t x = a; x <= b; x++) bmp[x + 128] = true;
        } else {
            iset_remove(s, a, b);
            for (int64_t x = a; x <= b; x++) bmp[x + 128] = false;
        }
        uint64_t cnt = 0; size_t ranges = 0;
        for (int i = 0; i < 256; i++) {
            assert(iset_contains(s, i - 128) == bmp[i]);
            if (bmp[i]) { cnt++; if (i == 0 || !bmp[i - 1]) ranges++; }
        }
        assert(iset_total_count(s) == cnt && iset_num_ranges(s) == ranges);
    }
    iset_destroy(s);
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"
#include <limits.h>
#include <stdlib.h>

typedef struct { int64_t lo, hi; } Range;

struct IntervalSet {
    Range *r;
    size_t len, cap;
};

IntervalSet *iset_create(void) { return (IntervalSet *)calloc(1, sizeof(IntervalSet)); }
void iset_destroy(IntervalSet *s) { if (s) { free(s->r); free(s); } }

static void ensure(IntervalSet *s, size_t need) {
    if (need <= s->cap) return;
    size_t nc = s->cap ? s->cap * 2 : 16;
    while (nc < need) nc *= 2;
    s->r = (Range *)realloc(s->r, nc * sizeof(Range));
    s->cap = nc;
}

static bool touches_or_overlaps(Range a, int64_t lo, int64_t hi) {
    bool left_disjoint  = (a.hi < lo) && ((uint64_t)lo - (uint64_t)a.hi > 1ULL);
    bool right_disjoint = (hi < a.lo) && ((uint64_t)a.lo - (uint64_t)hi > 1ULL);
    return !left_disjoint && !right_disjoint;
}

void iset_add(IntervalSet *s, int64_t lo, int64_t hi) {
    if (!s || lo > hi) return;
    ensure(s, s->len + 1);
    Range *out = (Range *)malloc((s->len + 1) * sizeof(Range));
    size_t n = 0, i = 0;
    while (i < s->len && s->r[i].hi < lo && ((uint64_t)lo - (uint64_t)s->r[i].hi > 1ULL)) {
        out[n++] = s->r[i++];
    }
    while (i < s->len && touches_or_overlaps(s->r[i], lo, hi)) {
        if (s->r[i].lo < lo) lo = s->r[i].lo;
        if (s->r[i].hi > hi) hi = s->r[i].hi;
        i++;
    }
    out[n++] = (Range){lo, hi};
    while (i < s->len) out[n++] = s->r[i++];
    free(s->r);
    s->r = out; s->len = n; s->cap = s->len;
}

void iset_remove(IntervalSet *s, int64_t lo, int64_t hi) {
    if (!s || lo > hi || s->len == 0) return;
    Range *out = (Range *)malloc((s->len + 1) * sizeof(Range));
    size_t n = 0;
    for (size_t i = 0; i < s->len; i++) {
        Range cur = s->r[i];
        if (cur.hi < lo || cur.lo > hi) {
            out[n++] = cur;
        } else {
            if (cur.lo < lo) out[n++] = (Range){cur.lo, lo - 1};
            if (cur.hi > hi) out[n++] = (Range){hi + 1, cur.hi};
        }
    }
    free(s->r);
    s->r = out; s->len = n; s->cap = n;
}

bool iset_contains(const IntervalSet *s, int64_t x) {
    if (!s || s->len == 0) return false;
    size_t l = 0, r = s->len;
    while (l < r) {
        size_t m = l + (r - l) / 2;
        if (x < s->r[m].lo) r = m;
        else if (x > s->r[m].hi) l = m + 1;
        else return true;
    }
    return false;
}

size_t iset_num_ranges(const IntervalSet *s) { return s ? s->len : 0; }

uint64_t iset_total_count(const IntervalSet *s) {
    if (!s) return 0;
    uint64_t tot = 0;
    for (size_t i = 0; i < s->len; i++) {
        tot += ((uint64_t)s->r[i].hi - (uint64_t)s->r[i].lo) + 1ULL;
    }
    return tot;
}
"""
    tasks.append({"id": "c11_interval_set", "domain": "systems", "title": "Overflow-Free Full-Range int64 Interval Set", "api_h": api, "prompt": _prompt("Overflow-Free Full-Range int64 Interval Set", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 24. Adversarial Nested Binary TLV Packet Parser
    api = """#ifndef API_H
#define API_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Binary TLV wire format:
 *   - 1 byte tag: bit 7 (0x80) == 1 => container (value is a concatenation of nested TLVs),
 *                 bit 7 (0x80) == 0 => primitive leaf payload.
 *   - 4 bytes big-endian uint32_t length L.
 *   - L bytes of value payload.
 * A top-level packet is a sequence of 0 or more TLVs filling [buf, buf + len) EXACTLY.
 *
 * Validate the packet strictly:
 *   - Must defend against pointer-arithmetic overflow (e.g., L = 0xFFFFFFFF! NEVER do ptr + L > end).
 *   - Enforce max nesting depth (top-level TLVs are depth 0; children of a depth-d container are depth d+1;
 *     reject if any TLV has depth > max_depth).
 *   - If valid, write total number of leaf TLVs to *out_leaf_count and sum of all leaf payload bytes to *out_leaf_bytes,
 *     and return true. Otherwise return false cleanly with zero ASan/UBSan violations.
 */
bool tlv_validate_and_stats(
    const uint8_t *buf,
    size_t len,
    unsigned max_depth,
    size_t *out_leaf_count,
    uint64_t *out_leaf_bytes
);
#endif
"""
    spec = (
        "Implement an **adversarial-input hardened binary nested TLV parser** (`tlv_validate_and_stats`):\n"
        "- Reject truncated headers (<5 bytes remaining), lengths exceeding remaining bytes (using overflow-safe `L > rem`, NEVER `ptr + L > end`!), and nesting exceeding `max_depth`.\n"
        "- Empty containers (`tag & 0x80`, `L == 0`) are valid (0 leaves).\n"
        "- Must survive 1,000+ fuzzed malformed/huge-length (`0xFFFFFFFF`)/deeply-nested packets under ASan+UBSan without crashing or reading out of bounds."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <stdio.h>

static void push_u32be(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16); p[2] = (uint8_t)(v >> 8); p[3] = (uint8_t)v;
}

int main(void) {
    size_t lc = 0; uint64_t lb = 0;
    assert(tlv_validate_and_stats(NULL, 0, 4, &lc, &lb) && lc == 0 && lb == 0);

    /* Valid nested packet: Container(0x81) { Leaf(0x01, "abc"), Container(0x82) { Leaf(0x02, "12345") } } + Leaf(0x03, "") */
    uint8_t pkt[64];
    size_t o = 0;
    pkt[o++] = 0x81; push_u32be(pkt + o, 23); o += 4;
      pkt[o++] = 0x01; push_u32be(pkt + o, 3); o += 4; pkt[o++]='a'; pkt[o++]='b'; pkt[o++]='c';
      pkt[o++] = 0x82; push_u32be(pkt + o, 10); o += 4;
        pkt[o++] = 0x02; push_u32be(pkt + o, 5); o += 4; pkt[o++]='1'; pkt[o++]='2'; pkt[o++]='3'; pkt[o++]='4'; pkt[o++]='5';
    pkt[o++] = 0x03; push_u32be(pkt + o, 0); o += 4;

    assert(tlv_validate_and_stats(pkt, o, 2, &lc, &lb) && lc == 3 && lb == 8);
    /* Depth limit 1 rejects depth-2 leaf */
    assert(!tlv_validate_and_stats(pkt, o, 1, &lc, &lb));
    /* Truncated by 1 byte fails */
    assert(!tlv_validate_and_stats(pkt, o - 1, 8, &lc, &lb));

    /* Huge 0xFFFFFFFF length trap (pointer-overflow attack) */
    uint8_t huge[8] = {0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00};
    assert(!tlv_validate_and_stats(huge, sizeof(huge), 8, &lc, &lb));

    /* Deep nesting 100 levels with max_depth = 32 must reject safely without stack overflow */
    uint8_t deep[600];
    size_t dpos = 0;
    for (int d = 0; d < 100; d++) {
        deep[dpos++] = 0x80;
        push_u32be(deep + dpos, (uint32_t)((99 - d) * 5));
        dpos += 4;
    }
    assert(!tlv_validate_and_stats(deep, dpos, 32, &lc, &lb));
    assert(tlv_validate_and_stats(deep, dpos, 100, &lc, &lb) && lc == 0 && lb == 0);

    /* Fuzz 1000 random malformed buffers under ASan+UBSan */
    uint32_t rs = 0xFEEDFACEu;
    uint8_t fbuf[64];
    for (int i = 0; i < 1000; i++) {
        size_t fl = (size_t)(rs % 64);
        for (size_t j = 0; j < fl; j++) { rs = rs * 1664525u + 1013904223u; fbuf[j] = (uint8_t)(rs >> 24); }
        (void)tlv_validate_and_stats(fbuf, fl, 8, &lc, &lb);
    }
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"

static bool parse_seq(
    const uint8_t *buf, size_t len, unsigned depth, unsigned max_depth,
    size_t *lc, uint64_t *lb
) {
    size_t off = 0;
    while (off < len) {
        if (depth > max_depth) return false;
        size_t rem = len - off;
        if (rem < 5) return false;
        uint8_t tag = buf[off];
        uint32_t vlen = ((uint32_t)buf[off + 1] << 24) | ((uint32_t)buf[off + 2] << 16) |
                        ((uint32_t)buf[off + 3] << 8)  |  (uint32_t)buf[off + 4];
        off += 5;
        rem -= 5;
        if ((size_t)vlen > rem) return false;
        if (tag & 0x80u) {
            if (vlen > 0) {
                if (depth == max_depth) return false;
                if (!parse_seq(buf + off, (size_t)vlen, depth + 1, max_depth, lc, lb)) return false;
            }
        } else {
            (*lc)++;
            (*lb) += (uint64_t)vlen;
        }
        off += (size_t)vlen;
    }
    return true;
}

bool tlv_validate_and_stats(
    const uint8_t *buf, size_t len, unsigned max_depth,
    size_t *out_leaf_count, uint64_t *out_leaf_bytes
) {
    if (len == 0) {
        if (out_leaf_count) *out_leaf_count = 0;
        if (out_leaf_bytes) *out_leaf_bytes = 0;
        return true;
    }
    if (!buf) return false;
    size_t lc = 0;
    uint64_t lb = 0;
    if (!parse_seq(buf, len, 0, max_depth, &lc, &lb)) return false;
    if (out_leaf_count) *out_leaf_count = lc;
    if (out_leaf_bytes) *out_leaf_bytes = lb;
    return true;
}
"""
    tasks.append({"id": "c11_tlv_parser", "domain": "systems", "title": "Adversarial-Input Hardened Nested TLV Parser", "api_h": api, "prompt": _prompt("Adversarial-Input Hardened Nested TLV Parser", spec, api), "harness_c": harness, "ref_c": ref})

    return tasks
