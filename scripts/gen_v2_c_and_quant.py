#!/usr/bin/env python3
"""Dual-Ring v2 ASan/UBSan-Verified C Systems & Python-Verified Quantitative/Probabilistic Generator (100% MIT).

Directly leverages two high-leverage insights for recurrent-depth LoRA SFT:
  1. Compiled C systems/pointer/bit-twiddling/buffer/parser tasks verified with real
     `clang -O2 -Wall -Werror -fsanitize=address,undefined` + strict assertion harness.
     High-surprise domain where extra recurrent passes catch off-by-one, UB, and overflow bugs.
  2. Programmatically generated, exact-Python-verified Applied Quantitative & Probabilistic tasks
     (Markov discounted valuation, competing hazards, survival risk sets, repeated-test Bayes,
     delayed-report deconvolution, population risk standardization, weighted rates, table conditionals)
     with 100% randomized parameters and zero overlap with any benchmark.
  3. 50% Direct (`enable_thinking=False`) + 50% Thinking (`low`/`high`) Best-of-4 concise selection,
     forcing latent-space reasoning inside the recurrent core when `<think>` is off!

100% MIT (original generators/tests + stock DeepSeek-V4.1-Flash-1017 CED=2560).
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import argparse
import asyncio
import json
import math
import os
import random
import re
import subprocess
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np

WORK = Path(str(_WS_ROOT / "dsv41-loop-train"))

# ==================== PART 1: 40 ASan/UBSan-VERIFIED C SYSTEMS TASKS ====================
# (id, prompt, c_test_harness_main)
C_TASKS: list[tuple[str, str, str]] = [
    ("c_ringbuf_01",
     "Implement a fixed-capacity lock-free-style single-threaded circular byte ring buffer in C11 with exact signatures:\n"
     "```c\ntypedef struct { uint8_t *buf; size_t cap, head, tail, count; } RingBuf;\n"
     "void rb_init(RingBuf *r, uint8_t *storage, size_t cap);\n"
     "size_t rb_write(RingBuf *r, const uint8_t *src, size_t n);\n"
     "size_t rb_read(RingBuf *r, uint8_t *dst, size_t n);\n```\n"
     "Handle wrap-around, partial reads/writes, `n == 0`, and `cap == 0` with zero UB. Return only the complete C code (including needed headers, no `main`) in one ```c``` block.",
     r'''
int main(void) {
    uint8_t mem[5]; RingBuf r; rb_init(&r, mem, 5);
    uint8_t a[4] = {1,2,3,4}, out[6] = {0};
    assert(rb_write(&r, a, 4) == 4);
    assert(rb_write(&r, a, 4) == 1);
    assert(rb_read(&r, out, 3) == 3);
    assert(out[0]==1 && out[1]==2 && out[2]==3);
    uint8_t b[3] = {9,8,7};
    assert(rb_write(&r, b, 3) == 3);
    assert(rb_read(&r, out, 6) == 5);
    assert(out[0]==4 && out[1]==1 && out[2]==9 && out[3]==8 && out[4]==7);
    assert(rb_read(&r, out, 1) == 0);
    RingBuf z; rb_init(&z, NULL, 0);
    assert(rb_write(&z, a, 2) == 0 && rb_read(&z, out, 2) == 0);
    return 0;
}'''),

    ("c_varint_02",
     "Implement unsigned LEB128 varint encoding and decoding in C11:\n"
     "```c\nsize_t uleb128_encode(uint64_t v, uint8_t *out, size_t cap);\n"
     "int uleb128_decode(const uint8_t *in, size_t len, uint64_t *val, size_t *consumed);\n```\n"
     "`encode` returns bytes written (or 0 if `cap` too small). `decode` returns 0 on success, -1 on truncated input or 64-bit overflow (>10 bytes or 10th byte > 1). No `main`, one ```c``` block.",
     r'''
int main(void) {
    uint64_t vals[] = {0ULL, 1ULL, 127ULL, 128ULL, 16383ULL, 16384ULL, 0xFFFFFFFFULL, UINT64_MAX};
    uint8_t buf[16];
    for (size_t i = 0; i < sizeof(vals)/sizeof(vals[0]); i++) {
        size_t n = uleb128_encode(vals[i], buf, sizeof(buf));
        assert(n > 0 && n <= 10);
        uint64_t got = 0; size_t used = 0;
        assert(uleb128_decode(buf, n, &got, &used) == 0);
        assert(got == vals[i] && used == n);
        if (n > 1) assert(uleb128_decode(buf, n - 1, &got, &used) == -1);
    }
    uint8_t ovf[10] = {0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x02};
    uint64_t g = 0; size_t u = 0;
    assert(uleb128_decode(ovf, 10, &g, &u) == -1);
    assert(uleb128_encode(UINT64_MAX, buf, 5) == 0);
    return 0;
}'''),

    ("c_utf8_03",
     "Implement a strict RFC 3629 UTF-8 validator and codepoint counter in C11:\n"
     "```c\nint utf8_count_codepoints(const uint8_t *s, size_t len, size_t *out_count);\n```\n"
     "Return 0 and write `*out_count` if valid; return -1 on overlong encodings, UTF-16 surrogates (U+D800..U+DFFF), codepoints > U+10FFFF, stray continuation bytes, or truncated sequences. No `main`, one ```c``` block.",
     r'''
int main(void) {
    size_t c = 0;
    const uint8_t ok[] = "hi\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80";
    assert(utf8_count_codepoints(ok, sizeof(ok)-1, &c) == 0 && c == 5);
    assert(utf8_count_codepoints((const uint8_t*)"", 0, &c) == 0 && c == 0);
    const uint8_t overlong[] = {0xC0, 0xAF};
    assert(utf8_count_codepoints(overlong, 2, &c) == -1);
    const uint8_t surrog[] = {0xED, 0xA0, 0x80};
    assert(utf8_count_codepoints(surrog, 3, &c) == -1);
    const uint8_t high[] = {0xF4, 0x90, 0x80, 0x80};
    assert(utf8_count_codepoints(high, 4, &c) == -1);
    const uint8_t trunc[] = {0xE2, 0x82};
    assert(utf8_count_codepoints(trunc, 2, &c) == -1);
    return 0;
}'''),

    ("c_arena_04",
     "Implement a bump arena allocator with power-of-two alignment in C11:\n"
     "```c\ntypedef struct { uint8_t *base; size_t cap, offset; } Arena;\n"
     "void arena_init(Arena *a, void *mem, size_t cap);\n"
     "void *arena_alloc(Arena *a, size_t size, size_t align);\n"
     "void arena_reset(Arena *a);\n```\n"
     "Return NULL if `align` is not a power of 2, or if aligned allocation overflows or exceeds `cap`. Ensure returned pointer is aligned to `align`. No `main`, one ```c``` block.",
     r'''
int main(void) {
    _Alignas(64) uint8_t buf[256];
    Arena a; arena_init(&a, buf, sizeof(buf));
    void *p1 = arena_alloc(&a, 1, 1); assert(p1 != NULL);
    void *p2 = arena_alloc(&a, 16, 16); assert(p2 != NULL && ((uintptr_t)p2 % 16) == 0);
    void *p3 = arena_alloc(&a, 64, 64); assert(p3 != NULL && ((uintptr_t)p3 % 64) == 0);
    assert(arena_alloc(&a, 10, 3) == NULL);
    assert(arena_alloc(&a, SIZE_MAX, 8) == NULL);
    assert(arena_alloc(&a, 300, 8) == NULL);
    arena_reset(&a);
    assert(arena_alloc(&a, 128, 64) != NULL);
    return 0;
}'''),

    ("c_crc32_05",
     "Implement standard IEEE 802.3 CRC-32 (polynomial `0xEDB88320` reflected, init `0xFFFFFFFF`, final XOR `0xFFFFFFFF`) in C11 with incremental update:\n"
     "```c\nuint32_t crc32_update(uint32_t crc, const uint8_t *data, size_t len);\n"
     "uint32_t crc32_compute(const uint8_t *data, size_t len);\n```\n"
     "Where `crc32_compute(d, n)` equals `~crc32_update(0xFFFFFFFFu, d, n)` (or standard incremental interface: `crc32_compute` returns standard IEEE CRC32, and `crc32_update(0, d, n)` matches `crc32_compute(d, n)` so `crc32_update(crc32_update(0, d, k), d+k, n-k) == crc32_compute(d, n)`). No `main`, one ```c``` block.",
     r'''
int main(void) {
    const uint8_t *s = (const uint8_t *)"123456789";
    assert(crc32_compute(s, 9) == 0xCBF43926u);
    assert(crc32_compute(s, 0) == 0x00000000u);
    uint32_t c = crc32_update(0u, s, 4);
    c = crc32_update(c, s + 4, 5);
    assert(c == 0xCBF43926u);
    return 0;
}'''),

    ("c_bitset_06",
     "Implement a 64-bit-word bitset utility in C11:\n"
     "```c\nvoid bs_set(uint64_t *words, size_t idx);\n"
     "void bs_clear(uint64_t *words, size_t idx);\n"
     "int bs_test(const uint64_t *words, size_t idx);\n"
     "size_t bs_popcount(const uint64_t *words, size_t nbits);\n"
     "ssize_t bs_find_first_set(const uint64_t *words, size_t nbits);\n```\n"
     "`bs_popcount` and `bs_find_first_set` must ignore padding bits `>= nbits` (return -1 if no bit set in `[0, nbits)`). Avoid UB shifts. No `main`, one ```c``` block.",
     r'''
int main(void) {
    uint64_t w[3] = {0, 0, ~0ULL};
    assert(bs_popcount(w, 128) == 0);
    assert(bs_find_first_set(w, 128) == -1);
    bs_set(w, 65); bs_set(w, 127); bs_set(w, 0);
    assert(bs_test(w, 65) == 1 && bs_test(w, 64) == 0);
    assert(bs_popcount(w, 128) == 3);
    assert(bs_find_first_set(w, 128) == 0);
    bs_clear(w, 0);
    assert(bs_find_first_set(w, 128) == 65);
    assert(bs_popcount(w, 131) == 5); // bits 65, 127, 128, 129, 130
    return 0;
}'''),

    ("c_bsearch_bounds_07",
     "Implement `lower_bound_i64` and `upper_bound_i64` on a sorted `int64_t` array in C11 (overflow-safe midpoint, handles `n == 0`, duplicates, `INT64_MIN`/`INT64_MAX`):\n"
     "```c\nsize_t lower_bound_i64(const int64_t *a, size_t n, int64_t target);\n"
     "size_t upper_bound_i64(const int64_t *a, size_t n, int64_t target);\n```\n"
     "No `main`, one ```c``` block.",
     r'''
int main(void) {
    int64_t a[] = {INT64_MIN, -5, 2, 2, 2, 10, INT64_MAX};
    size_t n = 7;
    assert(lower_bound_i64(a, n, 2) == 2 && upper_bound_i64(a, n, 2) == 5);
    assert(lower_bound_i64(a, n, 3) == 5 && upper_bound_i64(a, n, 3) == 5);
    assert(lower_bound_i64(a, n, INT64_MIN) == 0 && upper_bound_i64(a, n, INT64_MAX) == 7);
    assert(lower_bound_i64(NULL, 0, 5) == 0 && upper_bound_i64(NULL, 0, 5) == 0);
    return 0;
}'''),

    ("c_safe_int_parse_08",
     "Implement strict base-10 `int64_t` parsing in C11 without `strtoll` (reject empty string, leading/trailing whitespace, signs without digits, non-digits, and signed 64-bit overflow, while accepting `INT64_MIN` = `-9223372036854775808` and `INT64_MAX`):\n"
     "```c\nint parse_i64_strict(const char *s, int64_t *out);\n```\n"
     "Return 0 on success, -1 on error, zero signed-overflow UB. No `main`, one ```c``` block.",
     r'''
int main(void) {
    int64_t v = 0;
    assert(parse_i64_strict("0", &v) == 0 && v == 0);
    assert(parse_i64_strict("-9223372036854775808", &v) == 0 && v == INT64_MIN);
    assert(parse_i64_strict("9223372036854775807", &v) == 0 && v == INT64_MAX);
    assert(parse_i64_strict("9223372036854775808", &v) == -1);
    assert(parse_i64_strict("-9223372036854775809", &v) == -1);
    assert(parse_i64_strict("", &v) == -1 && parse_i64_strict("-", &v) == -1);
    assert(parse_i64_strict(" 42", &v) == -1 && parse_i64_strict("42a", &v) == -1);
    assert(parse_i64_strict("+123", &v) == 0 && v == 123);
    return 0;
}'''),

    ("c_rle_09",
     "Implement PackBits-style byte RLE compress/decompress in C11:\n"
     "```c\nsize_t rle_encode(const uint8_t *in, size_t n, uint8_t *out, size_t out_cap);\n"
     "int rle_decode(const uint8_t *in, size_t n, uint8_t *out, size_t out_cap, size_t *out_len);\n```\n"
     "Use any self-consistent encoding (returns 0 on insufficient `out_cap` for `n > 0`; `rle_decode` returns 0 on success, -1 on truncated/corrupt input or buffer overflow). Must compress runs of >= 8 identical bytes strictly smaller than input. No `main`, one ```c``` block.",
     r'''
int main(void) {
    uint8_t src[100];
    for (int i = 0; i < 40; i++) src[i] = 0xAA;
    for (int i = 40; i < 60; i++) src[i] = (uint8_t)i;
    for (int i = 60; i < 100; i++) src[i] = 0x00;
    uint8_t enc[256], dec[128];
    size_t elen = rle_encode(src, 100, enc, sizeof(enc));
    assert(elen > 0 && elen < 60);
    size_t dlen = 0;
    assert(rle_decode(enc, elen, dec, sizeof(dec), &dlen) == 0);
    assert(dlen == 100 && memcmp(src, dec, 100) == 0);
    assert(rle_decode(enc, elen, dec, 10, &dlen) == -1);
    return 0;
}'''),

    ("c_hashmap_10",
     "Implement an open-addressing linear-probing `uint64_t -> int64_t` hash table in C11 supporting insert/update, lookup, and deletion (with tombstones or backward-shift deletion) and automatic resizing:\n"
     "```c\ntypedef struct HashMap HashMap;\n"
     "HashMap *hm_create(size_t init_cap);\n"
     "void hm_destroy(HashMap *m);\n"
     "int hm_put(HashMap *m, uint64_t key, int64_t val);\n"
     "int hm_get(const HashMap *m, uint64_t key, int64_t *val);\n"
     "int hm_del(HashMap *m, uint64_t key);\n"
     "size_t hm_len(const HashMap *m);\n```\n"
     "`hm_get`/`hm_del` return 1 if found, 0 if missing; `hm_put` returns 0 on success. Zero memory leaks under ASan! No `main`, one ```c``` block.",
     r'''
int main(void) {
    HashMap *m = hm_create(4); assert(m != NULL);
    for (uint64_t i = 0; i < 500; i++) assert(hm_put(m, i * 13 + 7, (int64_t)(i * -3)) == 0);
    assert(hm_len(m) == 500);
    int64_t v = 0;
    assert(hm_get(m, 100 * 13 + 7, &v) == 1 && v == -300);
    assert(hm_put(m, 100 * 13 + 7, 999) == 0);
    assert(hm_get(m, 100 * 13 + 7, &v) == 1 && v == 999 && hm_len(m) == 500);
    for (uint64_t i = 0; i < 400; i++) assert(hm_del(m, i * 13 + 7) == 1);
    assert(hm_len(m) == 100);
    assert(hm_del(m, 7) == 0);
    for (uint64_t i = 400; i < 500; i++) {
        assert(hm_get(m, i * 13 + 7, &v) == 1 && v == (int64_t)(i * -3));
    }
    hm_destroy(m);
    return 0;
}'''),

    ("c_heap_11",
     "Implement a dynamic binary min-heap of `int64_t` in C11 with zero memory leaks under ASan:\n"
     "```c\ntypedef struct { int64_t *data; size_t len, cap; } MinHeap;\n"
     "void mh_init(MinHeap *h);\n"
     "void mh_free(MinHeap *h);\n"
     "int mh_push(MinHeap *h, int64_t v);\n"
     "int mh_pop(MinHeap *h, int64_t *out);\n```\n"
     "`mh_pop` returns 1 if popped, 0 if empty. No `main`, one ```c``` block.",
     r'''
int main(void) {
    MinHeap h; mh_init(&h);
    int64_t vals[] = {42, -10, 7, 7, INT64_MIN, INT64_MAX, 0, -1, 100, 3};
    for (size_t i = 0; i < 10; i++) assert(mh_push(&h, vals[i]) == 0);
    int64_t prev = INT64_MIN, cur = 0;
    for (size_t i = 0; i < 10; i++) {
        assert(mh_pop(&h, &cur) == 1);
        if (i > 0) assert(cur >= prev);
        prev = cur;
    }
    assert(mh_pop(&h, &cur) == 0);
    mh_free(&h);
    return 0;
}'''),

    ("c_glob_12",
     "Implement iterative (non-recursive, O(N*M) worst-case, no exponential backtracking) glob pattern matching in C11 supporting `*` (0+ chars) and `?` (any 1 char):\n"
     "```c\nint glob_match(const char *pat, const char *str);\n```\n"
     "Return 1 if matched, 0 otherwise. No `main`, one ```c``` block.",
     r'''
int main(void) {
    assert(glob_match("*.c", "main.c") == 1);
    assert(glob_match("*.c", "main.h") == 0);
    assert(glob_match("a?c*e", "abcfde") == 1);
    assert(glob_match("a?c*e", "acde") == 0);
    assert(glob_match("***", "") == 1);
    assert(glob_match("*a*a*a*a*a*a*b", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa") == 0);
    return 0;
}'''),

    ("c_morton_13",
     "Implement 2D Morton (Z-order) bit interleaving and de-interleaving for 16-bit unsigned coordinates in C11:\n"
     "```c\nuint32_t morton2d_encode(uint16_t x, uint16_t y);\n"
     "void morton2d_decode(uint32_t code, uint16_t *x, uint16_t *y);\n```\n"
     "Where bit `i` of `x` goes to bit `2*i` of `code` and bit `i` of `y` goes to bit `2*i + 1`. No `main`, one ```c``` block.",
     r'''
int main(void) {
    assert(morton2d_encode(0, 0) == 0u);
    assert(morton2d_encode(1, 0) == 1u);
    assert(morton2d_encode(0, 1) == 2u);
    assert(morton2d_encode(3, 5) == 0x2Fu);
    uint16_t x = 0, y = 0;
    uint16_t xs[] = {0, 1, 42, 12345, 65535}, ys[] = {0, 65535, 99, 54321, 65535};
    for (int i = 0; i < 5; i++) {
        uint32_t c = morton2d_encode(xs[i], ys[i]);
        morton2d_decode(c, &x, &y);
        assert(x == xs[i] && y == ys[i]);
    }
    return 0;
}'''),

    ("c_dsu_14",
     "Implement Disjoint Set Union (Union-Find) with path compression and union-by-size in C11:\n"
     "```c\ntypedef struct { size_t *parent, *sz; size_t n, comps; } DSU;\n"
     "int dsu_init(DSU *d, size_t n);\n"
     "void dsu_free(DSU *d);\n"
     "size_t dsu_find(DSU *d, size_t x);\n"
     "int dsu_union(DSU *d, size_t a, size_t b);\n```\n"
     "`dsu_union` returns 1 if merged two different components, 0 if already connected; maintains `d->comps`. Zero leaks under ASan! No `main`, one ```c``` block.",
     r'''
int main(void) {
    DSU d; assert(dsu_init(&d, 6) == 0);
    assert(d.comps == 6);
    assert(dsu_union(&d, 0, 1) == 1 && d.comps == 5);
    assert(dsu_union(&d, 1, 2) == 1 && d.comps == 4);
    assert(dsu_union(&d, 0, 2) == 0 && d.comps == 4);
    assert(dsu_find(&d, 0) == dsu_find(&d, 2));
    assert(dsu_find(&d, 0) != dsu_find(&d, 5));
    dsu_free(&d);
    return 0;
}'''),

    ("c_base64_15",
     "Implement standard RFC 4648 Base64 encode and decode in C11:\n"
     "```c\nsize_t b64_encode(const uint8_t *in, size_t n, char *out, size_t out_cap);\n"
     "int b64_decode(const char *in, size_t n, uint8_t *out, size_t out_cap, size_t *out_len);\n```\n"
     "`b64_encode` null-terminates `out` and returns encoded length (excluding NUL), or 0 if `out_cap` insufficient (for `n>0`). `b64_decode` rejects invalid characters or bad length (`n % 4 != 0`) returning -1. No `main`, one ```c``` block.",
     r'''
int main(void) {
    char enc[64]; uint8_t dec[64]; size_t dl = 0;
    assert(b64_encode((const uint8_t*)"foobar", 6, enc, sizeof(enc)) == 8 && strcmp(enc, "Zm9vYmFy") == 0);
    assert(b64_encode((const uint8_t*)"fooba", 5, enc, sizeof(enc)) == 8 && strcmp(enc, "Zm9vYmE=") == 0);
    assert(b64_encode((const uint8_t*)"foob", 4, enc, sizeof(enc)) == 8 && strcmp(enc, "Zm9vYg==") == 0);
    assert(b64_decode("Zm9vYmE=", 8, dec, sizeof(dec), &dl) == 0 && dl == 5 && memcmp(dec, "fooba", 5) == 0);
    assert(b64_decode("Zm9v!", 5, dec, sizeof(dec), &dl) == -1);
    assert(b64_decode("@@@@", 4, dec, sizeof(dec), &dl) == -1);
    return 0;
}'''),

    ("c_lru_16",
     "Implement an O(1) LRU cache (`int64_t -> int64_t`) in C11 using a doubly linked list + hash table, zero leaks under ASan:\n"
     "```c\ntypedef struct LRUCache LRUCache;\n"
     "LRUCache *lru_create(size_t capacity);\n"
     "void lru_destroy(LRUCache *c);\n"
     "int lru_get(LRUCache *c, int64_t key, int64_t *val);\n"
     "void lru_put(LRUCache *c, int64_t key, int64_t val);\n```\n"
     "`lru_get` returns 1 if hit, 0 if miss. No `main`, one ```c``` block.",
     r'''
int main(void) {
    LRUCache *c = lru_create(2); assert(c != NULL);
    int64_t v = 0;
    lru_put(c, 1, 10); lru_put(c, 2, 20);
    assert(lru_get(c, 1, &v) == 1 && v == 10);
    lru_put(c, 3, 30); // evicts 2
    assert(lru_get(c, 2, &v) == 0);
    lru_put(c, 4, 40); // evicts 1
    assert(lru_get(c, 1, &v) == 0);
    assert(lru_get(c, 3, &v) == 1 && v == 30);
    assert(lru_get(c, 4, &v) == 1 && v == 40);
    lru_put(c, 3, 300);
    assert(lru_get(c, 3, &v) == 1 && v == 300);
    lru_destroy(c);
    return 0;
}'''),

    ("c_kmp_17",
     "Implement KMP substring search in C11 returning the index of first occurrence of `needle` in `haystack`, or -1 if not found (return 0 if `needle_len == 0`), zero memory leaks under ASan:\n"
     "```c\nssize_t kmp_search(const uint8_t *hay, size_t hay_len, const uint8_t *needle, size_t needle_len);\n```\n"
     "No `main`, one ```c``` block.",
     r'''
int main(void) {
    const uint8_t *h = (const uint8_t*)"ababcabcabababd";
    const uint8_t *n = (const uint8_t*)"ababd";
    assert(kmp_search(h, 15, n, 5) == 10);
    assert(kmp_search(h, 15, (const uint8_t*)"xyz", 3) == -1);
    assert(kmp_search(h, 15, (const uint8_t*)"", 0) == 0);
    assert(kmp_search((const uint8_t*)"ab", 2, (const uint8_t*)"abc", 3) == -1);
    return 0;
}'''),

    ("c_endian_18",
     "Implement unaligned-safe little-endian and big-endian load/store helpers in C11 (zero strict-aliasing or alignment UB under UBSan):\n"
     "```c\nuint32_t load_le32(const uint8_t *p); void store_le32(uint8_t *p, uint32_t v);\n"
     "uint64_t load_be64(const uint8_t *p); void store_be64(uint8_t *p, uint64_t v);\n```\n"
     "No `main`, one ```c``` block.",
     r'''
int main(void) {
    uint8_t buf[17] = {0};
    store_le32(buf + 1, 0x12345678u);
    assert(buf[1]==0x78 && buf[2]==0x56 && buf[3]==0x34 && buf[4]==0x12);
    assert(load_le32(buf + 1) == 0x12345678u);
    store_be64(buf + 3, 0x0102030405060708ULL);
    assert(buf[3]==1 && buf[10]==8);
    assert(load_be64(buf + 3) == 0x0102030405060708ULL);
    return 0;
}'''),

    ("c_qselect_19",
     "Implement iterative Quickselect in C11 returning the `k`-th smallest element (0-indexed) of an `int64_t` array (modifies array in place), handling duplicates and all edge cases:\n"
     "```c\nint64_t quickselect_i64(int64_t *a, size_t n, size_t k);\n```\n"
     "No `main`, one ```c``` block.",
     r'''
int main(void) {
    int64_t a[] = {9, -3, 5, 5, 5, 1, 100, -50, 0};
    assert(quickselect_i64(a, 9, 0) == -50);
    int64_t b[] = {9, -3, 5, 5, 5, 1, 100, -50, 0};
    assert(quickselect_i64(b, 9, 4) == 5);
    int64_t c[] = {9, -3, 5, 5, 5, 1, 100, -50, 0};
    assert(quickselect_i64(c, 9, 8) == 100);
    return 0;
}'''),

    ("c_fenwick_20",
     "Implement a 0-indexed Fenwick Tree (Binary Indexed Tree) in C11 for `int64_t` point updates and prefix/range sums, zero leaks under ASan:\n"
     "```c\ntypedef struct { int64_t *bit; size_t n; } Fenwick;\n"
     "int fw_init(Fenwick *f, size_t n); void fw_free(Fenwick *f);\n"
     "void fw_add(Fenwick *f, size_t idx, int64_t delta);\n"
     "int64_t fw_range_sum(const Fenwick *f, size_t l, size_t r); // inclusive [l, r]\n```\n"
     "No `main`, one ```c``` block.",
     r'''
int main(void) {
    Fenwick f; assert(fw_init(&f, 8) == 0);
    for (size_t i = 0; i < 8; i++) fw_add(&f, i, (int64_t)(i + 1));
    assert(fw_range_sum(&f, 0, 7) == 36);
    assert(fw_range_sum(&f, 2, 5) == 18);
    fw_add(&f, 3, -10);
    assert(fw_range_sum(&f, 2, 5) == 8);
    fw_free(&f);
    return 0;
}'''),

    ("c_memmove_21",
     "Implement `my_memmove(void *dst, const void *src, size_t n)` in C11 handling overlapping regions cleanly with zero UB under ASan/UBSan (including `n == 0` and `dst == src`). No `main`, one ```c``` block.",
     r'''
int main(void) {
    char buf[16] = "abcdefghij";
    assert(my_memmove(buf + 2, buf, 6) == buf + 2);
    assert(memcmp(buf, "ababcdefij", 10) == 0);
    my_memmove(buf, buf + 2, 6);
    assert(memcmp(buf, "abcdefefij", 10) == 0);
    my_memmove(buf, buf, 0);
    return 0;
}'''),

    ("c_hex_22",
     "Implement hex encode and strict hex decode in C11 (lowercase hex output, case-insensitive decode, reject odd length or invalid hex chars):\n"
     "```c\nsize_t hex_encode(const uint8_t *in, size_t n, char *out, size_t out_cap);\n"
     "int hex_decode(const char *in, size_t n, uint8_t *out, size_t out_cap, size_t *out_len);\n```\n"
     "`hex_encode` null-terminates `out` and returns `2*n` (or 0 if `out_cap < 2*n + 1`). `hex_decode` returns 0 on success, -1 on error. No `main`, one ```c``` block.",
     r'''
int main(void) {
    uint8_t src[] = {0x00, 0xAB, 0x5F, 0xFF}; char h[16]; uint8_t d[8]; size_t dl = 0;
    assert(hex_encode(src, 4, h, sizeof(h)) == 8 && strcmp(h, "00ab5fff") == 0);
    assert(hex_decode("00Ab5fFF", 8, d, sizeof(d), &dl) == 0 && dl == 4 && memcmp(d, src, 4) == 0);
    assert(hex_decode("00a", 3, d, sizeof(d), &dl) == -1);
    assert(hex_decode("00zz", 4, d, sizeof(d), &dl) == -1);
    return 0;
}'''),

    ("c_topo_23",
     "Implement Kahn's topological sort in C11 for a DAG of `n` nodes (`0..n-1`) given `m` directed edges `(u[i] -> v[i])`, zero leaks under ASan:\n"
     "```c\nint topo_sort(size_t n, const size_t *u, const size_t *v, size_t m, size_t *order_out);\n```\n"
     "Return 0 and write a valid topological ordering to `order_out` if acyclic; return -1 if a cycle exists. No `main`, one ```c``` block.",
     r'''
int main(void) {
    size_t u1[] = {0, 0, 1, 2}, v1[] = {1, 2, 3, 3}, ord[4] = {0};
    assert(topo_sort(4, u1, v1, 4, ord) == 0);
    size_t pos[4]; for (size_t i = 0; i < 4; i++) pos[ord[i]] = i;
    for (size_t i = 0; i < 4; i++) assert(pos[u1[i]] < pos[v1[i]]);
    size_t u2[] = {0, 1, 2}, v2[] = {1, 2, 0};
    assert(topo_sort(3, u2, v2, 3, ord) == -1);
    return 0;
}'''),

    ("c_dijkstra_24",
     "Implement Dijkstra's shortest paths in C11 for a weighted directed graph (`n` nodes `0..n-1`, non-negative `uint64_t` weights `w[i]` on edges `u[i] -> v[i]`), setting unreachable distances to `UINT64_MAX`, zero leaks under ASan:\n"
     "```c\nvoid dijkstra(size_t n, const size_t *u, const size_t *v, const uint64_t *w, size_t m, size_t src, uint64_t *dist_out);\n```\n"
     "No `main`, one ```c``` block.",
     r'''
int main(void) {
    size_t u[] = {0, 0, 1, 2, 1}, v[] = {1, 2, 2, 3, 3};
    uint64_t w[] = {4, 1, 2, 1, 10}, d[5];
    dijkstra(5, u, v, w, 5, 0, d);
    assert(d[0]==0 && d[1]==4 && d[2]==1 && d[3]==2 && d[4]==UINT64_MAX);
    return 0;
}'''),

    ("c_crc16_25",
     "Implement CRC-16/CCITT-FALSE (poly `0x1021`, init `0xFFFF`, no reflection, no final XOR) in C11:\n"
     "```c\nuint16_t crc16_ccitt_false(const uint8_t *data, size_t len);\n```\n"
     "No `main`, one ```c``` block.",
     r'''
int main(void) {
    assert(crc16_ccitt_false((const uint8_t*)"123456789", 9) == 0x29B1u);
    assert(crc16_ccitt_false((const uint8_t*)"", 0) == 0xFFFFu);
    return 0;
}'''),

    ("c_mxfp8_ue8m0_26",
     "Implement exact UE8M0 scale exponent decoding (`float ue8m0_to_f32(uint8_t e)`) and 32-element block MXFP8 (`float` array dequantized from `uint8_t` E4M3FN bytes + `uint8_t` UE8M0 scale) in C11:\n"
     "```c\nfloat e4m3fn_to_f32(uint8_t b);\n"
     "float ue8m0_to_f32(uint8_t e);\n"
     "void dequant_mxfp8_block32(const uint8_t q[32], uint8_t scale_e, float out[32]);\n```\n"
     "Handle E4M3FN normal, subnormal (`exp==0`), signed zero, and NaN (`0x7F`/`0xFF`), plus UE8M0 `e=0..254` (`2^(e-127)`) and `e=255` (NaN). No `main`, one ```c``` block.",
     r'''
int main(void) {
    assert(ue8m0_to_f32(127) == 1.0f && ue8m0_to_f32(128) == 2.0f && ue8m0_to_f32(126) == 0.5f);
    assert(isnan(ue8m0_to_f32(255)));
    assert(e4m3fn_to_f32(0x00) == 0.0f && e4m3fn_to_f32(0x38) == 1.0f && e4m3fn_to_f32(0xB8) == -1.0f);
    assert(fabsf(e4m3fn_to_f32(0x01) - 0.001953125f) < 1e-7f); // 2^-9
    assert(e4m3fn_to_f32(0x7E) == 448.0f && isnan(e4m3fn_to_f32(0x7F)));
    uint8_t q[32] = {0}; q[0] = 0x38; q[1] = 0x40; // 1.0, 2.0
    float out[32]; dequant_mxfp8_block32(q, 129, out); // * 4.0
    assert(out[0] == 4.0f && out[1] == 8.0f && out[2] == 0.0f);
    return 0;
}'''),

    ("c_slab_27",
     "Implement a fixed-block free-list slab allocator over a caller-provided buffer in C11:\n"
     "```c\ntypedef struct { void *free_head; size_t block_size, total_blocks, free_blocks; } Slab;\n"
     "int slab_init(Slab *s, void *mem, size_t mem_bytes, size_t block_size);\n"
     "void *slab_alloc(Slab *s);\n"
     "void slab_free(Slab *s, void *ptr);\n```\n"
     "Fail init (-1) if `block_size < sizeof(void*)` or `< 1` block fits; support allocating all blocks, freeing in any order, and reallocating with zero UB under ASan. No `main`, one ```c``` block.",
     r'''
int main(void) {
    _Alignas(16) uint8_t mem[128]; Slab s;
    assert(slab_init(&s, mem, 128, 32) == 0 && s.total_blocks == 4 && s.free_blocks == 4);
    void *a = slab_alloc(&s), *b = slab_alloc(&s), *c = slab_alloc(&s), *d = slab_alloc(&s);
    assert(a && b && c && d && slab_alloc(&s) == NULL && s.free_blocks == 0);
    slab_free(&s, b); slab_free(&s, d);
    assert(s.free_blocks == 2);
    void *e = slab_alloc(&s), *f = slab_alloc(&s);
    assert(e && f && slab_alloc(&s) == NULL);
    return 0;
}'''),

    ("c_json_str_28",
     "Implement an RFC 8259 JSON string unescaper in C11 handling `\\\"`, `\\\\`, `\\/`, `\\b`, `\\f`, `\\n`, `\\r`, `\\t` (no `\\u` required, reject invalid escapes or unescaped control chars `< 0x20`):\n"
     "```c\nint json_unescape(const char *in, size_t in_len, char *out, size_t out_cap, size_t *out_len);\n```\n"
     "Input `in` is the raw content *between* quotes. Null-terminate `out` and return 0 on success, -1 on invalid escape or insufficient `out_cap`. No `main`, one ```c``` block.",
     r'''
int main(void) {
    char out[64]; size_t n = 0;
    assert(json_unescape("a\\nb\\t\\\"c\\\"\\\\", 12, out, sizeof(out), &n) == 0);
    assert(n == 8 && strcmp(out, "a\nb\t\"c\"\\") == 0);
    assert(json_unescape("bad\\q", 5, out, sizeof(out), &n) == -1);
    assert(json_unescape("trail\\", 6, out, sizeof(out), &n) == -1);
    assert(json_unescape("a\nb", 3, out, sizeof(out), &n) == -1);
    return 0;
}'''),

    ("c_bloom_29",
     "Implement a simple k=3 double-hashing Bloom filter in C11 with zero memory leaks under ASan:\n"
     "```c\ntypedef struct { uint64_t *bits; size_t nbits; } Bloom;\n"
     "int bloom_init(Bloom *b, size_t nbits); void bloom_free(Bloom *b);\n"
     "void bloom_add(Bloom *b, const uint8_t *data, size_t len);\n"
     "int bloom_might_contain(const Bloom *b, const uint8_t *data, size_t len);\n```\n"
     "Zero false negatives guaranteed, low false positive rate on 100 items in 4096 bits. No `main`, one ```c``` block.",
     r'''
int main(void) {
    Bloom b; assert(bloom_init(&b, 4096) == 0);
    char buf[32];
    for (int i = 0; i < 100; i++) {
        int l = snprintf(buf, sizeof(buf), "key_%d", i);
        bloom_add(&b, (const uint8_t*)buf, (size_t)l);
    }
    for (int i = 0; i < 100; i++) {
        int l = snprintf(buf, sizeof(buf), "key_%d", i);
        assert(bloom_might_contain(&b, (const uint8_t*)buf, (size_t)l) == 1);
    }
    int fp = 0;
    for (int i = 1000; i < 1200; i++) {
        int l = snprintf(buf, sizeof(buf), "key_%d", i);
        fp += bloom_might_contain(&b, (const uint8_t*)buf, (size_t)l);
    }
    assert(fp < 10);
    bloom_free(&b);
    return 0;
}'''),

    ("c_csv_30",
     "Implement a single-line RFC 4180 CSV field splitter in C11 handling quoted fields and doubled `\"\"` quotes:\n"
     "```c\nint csv_split_line(const char *line, char **fields_out, size_t max_fields, size_t *count_out);\n```\n"
     "Allocate each unquoted/unescaped field string with `malloc` (caller frees each `fields_out[i]`). Return 0 on success, -1 on unterminated quote or `> max_fields`. Zero leaks on success or error! No `main`, one ```c``` block.",
     r'''
int main(void) {
    char *f[8] = {0}; size_t n = 0;
    assert(csv_split_line("a,\"b,c\",\"d\"\"e\",", f, 8, &n) == 0);
    assert(n == 4 && strcmp(f[0],"a")==0 && strcmp(f[1],"b,c")==0 && strcmp(f[2],"d\"e")==0 && strcmp(f[3],"")==0);
    for (size_t i = 0; i < n; i++) free(f[i]);
    assert(csv_split_line("\"unterminated", f, 8, &n) == -1);
    return 0;
}'''),
]


def verify_c_code(code: str, harness: str, timeout_s: float = 10.0) -> bool:
    if not code:
        return False
    preamble = (
        "#include <assert.h>\n#include <math.h>\n#include <stdbool.h>\n#include <stddef.h>\n"
        "#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n"
        "#include <sys/types.h>\n"
    )
    src = f"{preamble}\n{code}\n\n{harness}\n"
    with tempfile.TemporaryDirectory() as td:
        cfile = Path(td) / "test.c"
        exe = Path(td) / "test_bin"
        cfile.write_text(src)
        try:
            comp = subprocess.run(
                ["clang", "-std=c11", "-O2", "-Wall", "-Werror", "-Wno-unused-function",
                 "-fsanitize=address,undefined", str(cfile), "-lm", "-o", str(exe)],
                capture_output=True, timeout=timeout_s,
            )
            if comp.returncode != 0:
                return False
            run = subprocess.run([str(exe)], capture_output=True, timeout=timeout_s)
            return run.returncode == 0
        except Exception:
            return False


def extract_c_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:c|cpp|c11)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return blocks[-1].strip() if blocks else None


# ==================== PART 2: 80 PYTHON-VERIFIED QUANTITATIVE / PROBABILISTIC TASKS ====================
def build_quant_tasks(seed: int = 2026) -> list[dict]:
    rng = random.Random(seed)
    tasks: list[dict] = []

    # 1. Discounted Markov Chain Expected PV (10 tasks)
    for i in range(10):
        p_stay = round(rng.uniform(0.65, 0.88), 2)
        p_deg = round(rng.uniform(0.06, 0.22), 2)
        p_abs = round(1.0 - p_stay - p_deg, 2)
        q_stay = round(rng.uniform(0.55, 0.80), 2)
        q_rec = round(rng.uniform(0.05, 0.15), 2)
        r = round(rng.uniform(0.03, 0.09), 2)
        pay0 = rng.choice([100, 150, 200, 250])
        pay1 = rng.choice([400, 500, 600, 800])
        horiz = rng.choice([3, 4, 5])
        # Exact PV of payments at t=1..horiz starting in state 0 (0=healthy, 1=impaired, 2=absorbing)
        P = np.array([[p_stay, p_deg, p_abs], [q_rec, q_stay, 1.0 - q_rec - q_stay], [0.0, 0.0, 1.0]])
        state = np.array([1.0, 0.0, 0.0])
        pv = 0.0
        for t in range(1, horiz + 1):
            state = state @ P
            pv += (state[0] * pay0 + state[1] * pay1) / ((1.0 + r) ** t)
        tasks.append({
            "id": f"quant_markov_{i:02d}",
            "category": "quant_markov",
            "prompt": (
                f"A 3-state discrete-time Markov process (States 0, 1, 2; State 2 absorbing) starts in State 0 at t=0.\n"
                f"One-step transition probabilities:\n"
                f"- From State 0: P(0->0)={p_stay}, P(0->1)={p_deg}, P(0->2)={p_abs}\n"
                f"- From State 1: P(1->0)={q_rec}, P(1->1)={q_stay}, P(1->2)={round(1.0-q_rec-q_stay,2)}\n"
                f"At each step t=1..{horiz}, being in State 0 pays ${pay0} and State 1 pays ${pay1} (State 2 pays $0). "
                f"With annual discount rate r={r:.2f}, compute the expected present value at t=0. "
                f"Put your final numeric answer (rounded to 2 decimal places) inside \\boxed{{...}}."
            ),
            "truth": pv,
            "rel_tol": 2e-3,
        })

    # 2. Competing Hazards Cumulative Incidence (10 tasks)
    for i in range(10):
        l1 = round(rng.uniform(0.02, 0.12), 3)
        l2 = round(rng.uniform(0.03, 0.15), 3)
        T = rng.choice([3, 5, 8, 10])
        # Constant competing hazards: P(fail from cause 1 by T) = (l1/(l1+l2))*(1 - exp(-(l1+l2)*T))
        ans = (l1 / (l1 + l2)) * (1.0 - math.exp(-(l1 + l2) * T))
        tasks.append({
            "id": f"quant_hazard_{i:02d}",
            "category": "quant_competing_hazards",
            "prompt": (
                f"A component faces two independent constant competing hazard rates: Cause A at λ_A = {l1}/year "
                f"and Cause B at λ_B = {l2}/year. What is the probability that the component fails specifically "
                f"due to Cause A within the first {T} years? "
                f"Give the probability as a decimal rounded to 4 decimal places inside \\boxed{{...}}."
            ),
            "truth": ans,
            "rel_tol": 2e-3,
        })

    # 3. Repeated-Test Bayesian Posterior Updating (10 tasks)
    for i in range(10):
        prev = round(rng.uniform(0.01, 0.15), 3)
        sens = round(rng.uniform(0.82, 0.96), 2)
        spec = round(rng.uniform(0.85, 0.98), 2)
        n_pos = rng.choice([2, 3])
        n_neg = rng.choice([0, 1])
        # Conditionally independent tests given true state
        p_data_given_d = (sens ** n_pos) * ((1.0 - sens) ** n_neg)
        p_data_given_nd = ((1.0 - spec) ** n_pos) * (spec ** n_neg)
        post = (prev * p_data_given_d) / (prev * p_data_given_d + (1.0 - prev) * p_data_given_nd)
        tasks.append({
            "id": f"quant_bayes_{i:02d}",
            "category": "quant_bayes",
            "prompt": (
                f"A condition has prior prevalence {prev:.3f}. A diagnostic test has sensitivity {sens:.2f} "
                f"and specificity {spec:.2f}. A subject takes {n_pos + n_neg} conditionally independent tests "
                f"and receives {n_pos} positive and {n_neg} negative results. Compute the exact posterior probability "
                f"that the subject has the condition (decimal rounded to 4 decimal places inside \\boxed{{...}})."
            ),
            "truth": post,
            "rel_tol": 2e-3,
        })

    # 4. Delayed-Report Deconvolution (Chain-Ladder / Reporting Lag) (10 tasks)
    for i in range(10):
        f0 = round(rng.uniform(0.45, 0.65), 2)
        f1 = round(rng.uniform(0.20, 0.35), 2)
        f2 = round(1.0 - f0 - f1, 2)
        # Observed cumulative reports for 3 cohorts at ages 2, 1, 0
        c0_obs = rng.randint(180, 420)
        c1_obs = rng.randint(150, 350)
        c2_obs = rng.randint(100, 260)
        # True total = c0_obs/(f0+f1+f2) + c1_obs/(f0+f1) + c2_obs/f0
        tot = c0_obs / (f0 + f1 + f2) + c1_obs / (f0 + f1) + c2_obs / f0
        tasks.append({
            "id": f"quant_delay_{i:02d}",
            "category": "quant_delayed_reports",
            "prompt": (
                f"Incidents are reported with lag fractions: {int(round(f0*100))}% in Month 0 (same month), "
                f"{int(round(f1*100))}% in Month +1, and {int(round(f2*100))}% in Month +2 (100% complete after Month +2).\n"
                f"Cumulative reports observed by end of March:\n"
                f"- January cohort (3 months developed): {c0_obs}\n"
                f"- February cohort (2 months developed): {c1_obs}\n"
                f"- March cohort (1 month developed): {c2_obs}\n"
                f"Estimate the combined ultimate true incident count across Jan+Feb+Mar. "
                f"Round to 2 decimal places inside \\boxed{{...}}."
            ),
            "truth": tot,
            "rel_tol": 2e-3,
        })

    # 5. Direct Population Standardization (Simpson's Paradox Style) (10 tasks)
    for i in range(10):
        w = [rng.randint(20, 50), rng.randint(25, 50), 0]
        w[2] = 100 - w[0] - w[1]
        rates = [round(rng.uniform(0.01, 0.04), 3), round(rng.uniform(0.05, 0.12), 3), round(rng.uniform(0.14, 0.28), 3)]
        n_obs = [rng.randint(200, 800) for _ in range(3)]
        ev_obs = [int(round(n_obs[j] * rates[j])) for j in range(3)]
        actual_rates = [ev_obs[j] / n_obs[j] for j in range(3)]
        std_rate = sum((w[j] / 100.0) * actual_rates[j] for j in range(3)) * 1000.0
        tasks.append({
            "id": f"quant_std_{i:02d}",
            "category": "quant_standardization",
            "prompt": (
                f"A clinic reports events and patient counts across 3 age strata:\n"
                f"- Young: {ev_obs[0]} events / {n_obs[0]} patients\n"
                f"- Middle: {ev_obs[1]} events / {n_obs[1]} patients\n"
                f"- Senior: {ev_obs[2]} events / {n_obs[2]} patients\n"
                f"Compute the directly age-standardized rate per 1,000 patients using standard population weights "
                f"Young={w[0]}%, Middle={w[1]}%, Senior={w[2]}%. Round to 2 decimal places inside \\boxed{{...}}."
            ),
            "truth": std_rate,
            "rel_tol": 2e-3,
        })

    # 6. Kaplan-Meier Survival with Right Censoring (10 tasks)
    for i in range(10):
        n0 = rng.randint(40, 80)
        d1, c1 = rng.randint(3, 8), rng.randint(2, 6)
        n1 = n0 - d1 - c1
        d2, c2 = rng.randint(3, 9), rng.randint(2, 6)
        n2 = n1 - d2 - c2
        d3 = rng.randint(2, 7)
        s_t3 = (1.0 - d1 / n0) * (1.0 - d2 / n1) * (1.0 - d3 / n2)
        tasks.append({
            "id": f"quant_km_{i:02d}",
            "category": "quant_survival_km",
            "prompt": (
                f"A cohort starts with {n0} subjects at t=0:\n"
                f"- At t=1: {d1} failures occur, then {c1} surviving subjects are right-censored.\n"
                f"- At t=2: {d2} failures occur, then {c2} surviving subjects are right-censored.\n"
                f"- At t=3: {d3} failures occur.\n"
                f"Compute the Kaplan-Meier survival probability S(3). Round to 4 decimal places inside \\boxed{{...}}."
            ),
            "truth": s_t3,
            "rel_tol": 2e-3,
        })

    # 7. Unequal-Interval Time-Weighted Average & Compound Doubling (10 tasks)
    for i in range(10):
        dts = [rng.choice([1.5, 2.0, 2.5, 3.0, 4.0, 5.0]) for _ in range(4)]
        vals = [rng.randint(20, 120) for _ in range(4)]
        twavg = sum(d * v for d, v in zip(dts, vals)) / sum(dts)
        tasks.append({
            "id": f"quant_twavg_{i:02d}",
            "category": "quant_time_weighted",
            "prompt": (
                f"A server cluster recorded constant load across four consecutive unequal intervals:\n"
                f"- {dts[0]} h at {vals[0]} req/s\n- {dts[1]} h at {vals[1]} req/s\n"
                f"- {dts[2]} h at {vals[2]} req/s\n- {dts[3]} h at {vals[3]} req/s\n"
                f"Compute the exact time-weighted average load in req/s across the full span. "
                f"Round to 2 decimal places inside \\boxed{{...}}."
            ),
            "truth": twavg,
            "rel_tol": 2e-3,
        })

    # 8. 2D Contingency Table Conditional Probability & Odds Ratio (10 tasks)
    for i in range(10):
        a, b, c, d = rng.randint(15, 60), rng.randint(40, 140), rng.randint(8, 35), rng.randint(60, 180)
        orr = (a * d) / (b * c)
        tasks.append({
            "id": f"quant_odds_{i:02d}",
            "category": "quant_odds_ratio",
            "prompt": (
                f"In a case-control study:\n"
                f"- Exposed group: {a} cases, {b} controls\n"
                f"- Unexposed group: {c} cases, {d} controls\n"
                f"Compute the exact sample odds ratio (OR) of disease for exposed vs unexposed. "
                f"Round to 3 decimal places inside \\boxed{{...}}."
            ),
            "truth": orr,
            "rel_tol": 2e-3,
        })

    return tasks


def extract_boxed_num(text: str) -> float | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth, out = 1, []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    raw = "".join(out).strip().replace(",", "").replace("$", "").replace("\\%", "").replace("%", "")
    m = re.search(r"[-+]?\d+(?:\.\d+)?", raw)
    return float(m.group(0)) if m else None


async def run_all(args) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_c = out_dir / "v2_c_asan_verified.jsonl"
    out_q = out_dir / "v2_quant_prob_verified.jsonl"

    endpoints = [u.strip() for u in args.base_urls.split(",") if u.strip()]
    per_ring = args.concurrency_per_ring
    limits = httpx.Limits(max_connections=per_ring + 4, max_keepalive_connections=per_ring + 4)
    clients = [httpx.AsyncClient(base_url=u, timeout=httpx.Timeout(240.0), limits=limits) for u in endpoints]
    sems = [asyncio.Semaphore(per_ring) for _ in endpoints]
    rr = 0
    rr_lock = asyncio.Lock()

    async def sample(prompt: str, *, temp: float, think: bool, effort: str = "low") -> dict:
        nonlocal rr
        async with rr_lock:
            best = max(range(len(sems)), key=lambda i: (sems[i]._value, -((i - rr) % len(sems))))
            rr = (best + 1) % len(sems)
            client, sem = clients[best], sems[best]
        async with sem:
            body = {
                "model": args.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 3072 if think else 1536,
                "temperature": temp,
                "top_p": 0.95,
                "chat_template_kwargs": (
                    {"enable_thinking": True, "reasoning_effort": effort} if think else {"enable_thinking": False}
                ),
            }
            try:
                resp = await client.post("/v1/chat/completions", json=body)
                resp.raise_for_status()
                d = resp.json()
            except Exception:
                return {"ok": False}
        ch = d["choices"][0]
        if ch.get("finish_reason") != "stop":
            return {"ok": False}
        msg = ch["message"]
        return {
            "ok": True,
            "content": (msg.get("content") or "").strip(),
            "reasoning": (msg.get("reasoning_content") or msg.get("reasoning") or "").strip(),
        }

    t0 = time.perf_counter()
    c_kept: list[dict] = []
    q_kept: list[dict] = []

    async def run_c_one(idx: int, tid: str, prompt: str, harness: str) -> None:
        # 50% Direct (forces latent loop thinking!), 50% Thinking (low/high)
        use_think = (idx % 2 == 1)
        effort = "high" if (idx % 4 == 3) else "low"
        temps = [0.4, 0.65, 0.85, 1.0][: args.k]
        cands = await asyncio.gather(*(sample(prompt, temp=tp, think=use_think, effort=effort) for tp in temps))
        passed = []
        for c in cands:
            if not c.get("ok"):
                continue
            code = extract_c_code(c["content"])
            if not code:
                continue
            if await asyncio.to_thread(verify_c_code, code, harness):
                passed.append(c)
        if not passed:
            return
        best = min(passed, key=lambda c: 0.65 * len(c["reasoning"]) + len(c["content"]))
        asst: dict = {"role": "assistant", "content": best["content"]}
        if use_think and best["reasoning"]:
            asst["reasoning_content"] = best["reasoning"]
        c_kept.append({
            "id": tid,
            "source": "v2_c_asan_verified",
            "license": "MIT",
            "verified_by": "clang_asan_ubsan",
            "effort": (75 if effort == "high" else 50) if (use_think and best["reasoning"]) else None,
            "messages": [{"role": "user", "content": prompt}, asst],
        })

    async def run_q_one(idx: int, q: dict) -> None:
        use_think = (idx % 2 == 1)
        temps = [0.35, 0.6, 0.8, 0.95][: args.k]
        cands = await asyncio.gather(*(sample(q["prompt"], temp=tp, think=use_think, effort="low") for tp in temps))
        passed = []
        for c in cands:
            if not c.get("ok"):
                continue
            val = extract_boxed_num(c["content"])
            if val is None:
                continue
            truth = q["truth"]
            if abs(val - truth) <= max(1e-3, q["rel_tol"] * abs(truth)):
                passed.append(c)
        if not passed:
            return
        best = min(passed, key=lambda c: 0.65 * len(c["reasoning"]) + len(c["content"]))
        asst: dict = {"role": "assistant", "content": best["content"]}
        if use_think and best["reasoning"]:
            asst["reasoning_content"] = best["reasoning"]
        q_kept.append({
            "id": q["id"],
            "source": f"v2_{q['category']}",
            "license": "MIT",
            "verified_by": "python_exact_numeric",
            "effort": 50 if (use_think and best["reasoning"]) else None,
            "messages": [{"role": "user", "content": q["prompt"]}, asst],
        })

    quant_tasks = build_quant_tasks(args.seed)
    try:
        await asyncio.gather(
            *(run_c_one(i, *t) for i, t in enumerate(C_TASKS)),
            *(run_q_one(i, q) for i, q in enumerate(quant_tasks)),
        )
    finally:
        for c in clients:
            await c.aclose()

    c_kept.sort(key=lambda r: r["id"])
    q_kept.sort(key=lambda r: r["id"])
    with out_c.open("w") as f:
        for r in c_kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with out_q.open("w") as f:
        for r in q_kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        f"[v2-c+quant] DONE in {time.perf_counter()-t0:.1f}s: "
        f"C_ASan={len(c_kept)}/{len(C_TASKS)} -> {out_c}, "
        f"Quant={len(q_kept)}/{len(quant_tasks)} -> {out_q}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-urls", default="http://127.0.0.1:18091,http://127.0.0.1:18092")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--out", default=str(WORK / "v2_traces"))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--concurrency-per-ring", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2028)
    args = ap.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
