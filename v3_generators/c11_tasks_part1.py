"""Part 1 of the MIT v3 C11 Systems & Kernels Benchmark Pack (12 unique tasks across 4 domains).

Domains:
  1. Memory Allocators & Arenas (3): bump_arena, coalescing_heap, lru_cache
  2. Data Structures & Buffers (3): byte_ringbuf, indexed_minheap, robinhood_ht
  3. Bit & Wire Codecs (3): varint_zigzag, utf8_validator, bitstream_rw
  4. Parsers & String Engines (3): glob_match, expr_eval, aho_corasick

Every task is 100% original MIT, verified under `clang -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined`.
"""
from __future__ import annotations

from typing import Any


def _prompt(title: str, spec: str, api_h: str) -> str:
    return (
        f"Implement the following C11 systems module: **{title}**.\n\n"
        f"{spec}\n\n"
        f"Your code will be compiled together with a test harness against this exact `api.h` header using:\n"
        f"`clang -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer sol.c harness.c -lm`\n\n"
        f"```c\n{api_h.strip()}\n```\n\n"
        f"Requirements:\n"
        f"- Include `#include \"api.h\"` (and any standard C11 headers you need).\n"
        f"- Implement every declared function cleanly with zero compiler warnings, zero UB, and zero memory leaks.\n"
        f"- Do NOT define `main()`.\n"
        f"- Return only the complete C11 implementation inside a single ```c``` code block."
    )


def build_tasks_part1() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ 1. Bump Arena
    api = """#ifndef API_H
#define API_H
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t *buf;
    size_t cap;
    size_t off;
} BumpArena;

void arena_init(BumpArena *a, void *backing_buf, size_t cap);
void *arena_alloc(BumpArena *a, size_t size, size_t align);
size_t arena_mark(const BumpArena *a);
void arena_rewind(BumpArena *a, size_t mark);
size_t arena_remaining(const BumpArena *a);
#endif
"""
    spec = (
        "Implement an overflow-safe aligned bump-pointer arena:\n"
        "- `arena_init`: initialize arena over `[backing_buf, backing_buf + cap)` with `off = 0`.\n"
        "- `arena_alloc(a, size, align)`: allocate `size` bytes aligned to `align`.\n"
        "  * `align` must be a non-zero power of two; if not, return `NULL`.\n"
        "  * If `size == 0`, still align the current pointer (within capacity) and return the aligned pointer (or `NULL` if aligning exceeds `cap`).\n"
        "  * Compute alignment using the actual pointer address `(uintptr_t)(a->buf + a->off)` so returned pointers satisfy `((uintptr_t)p % align) == 0` even when `backing_buf` is unaligned.\n"
        "  * Guard against `size_t` / `uintptr_t` arithmetic overflow (`size` near `SIZE_MAX` or huge `align`). Return `NULL` without mutating `a->off` on failure.\n"
        "- `arena_mark`: return current offset.\n"
        "- `arena_rewind`: restore `a->off = mark` if `mark <= a->off` (ignore invalid forward marks).\n"
        "- `arena_remaining`: return `a->cap - a->off`."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    uint8_t *raw = (uint8_t *)malloc(4096);
    assert(raw != NULL);
    /* Intentionally misalign backing buffer by +3 bytes */
    BumpArena a;
    arena_init(&a, raw + 3, 2048);
    assert(arena_remaining(&a) == 2048);

    /* Reject bad alignments */
    assert(arena_alloc(&a, 16, 0) == NULL);
    assert(arena_alloc(&a, 16, 3) == NULL);
    assert(arena_alloc(&a, 16, 6) == NULL);
    assert(arena_alloc(&a, SIZE_MAX, 8) == NULL);
    assert(arena_alloc(&a, SIZE_MAX - 4, 16) == NULL);
    assert(arena_mark(&a) == 0);

    size_t m0 = arena_mark(&a);
    void *p1 = arena_alloc(&a, 13, 16);
    assert(p1 != NULL && ((uintptr_t)p1 % 16) == 0);
    memset(p1, 0xAA, 13);

    void *p2 = arena_alloc(&a, 32, 64);
    assert(p2 != NULL && ((uintptr_t)p2 % 64) == 0);
    assert((uint8_t *)p2 >= (uint8_t *)p1 + 13);
    memset(p2, 0xBB, 32);

    size_t m1 = arena_mark(&a);
    void *p3 = arena_alloc(&a, 128, 128);
    assert(p3 != NULL && ((uintptr_t)p3 % 128) == 0);
    /* Ignore invalid forward rewind */
    arena_rewind(&a, m1 + 5000);
    assert(arena_mark(&a) > m1);

    /* Valid rewind frees p3 but preserves p1 & p2 */
    arena_rewind(&a, m1);
    assert(arena_mark(&a) == m1);
    for (int i = 0; i < 13; i++) assert(((uint8_t *)p1)[i] == 0xAA);
    for (int i = 0; i < 32; i++) assert(((uint8_t *)p2)[i] == 0xBB);

    /* Exhaust capacity cleanly */
    size_t rem = arena_remaining(&a);
    assert(arena_alloc(&a, rem + 1, 1) == NULL);
    assert(arena_remaining(&a) == rem);
    void *p4 = arena_alloc(&a, rem, 1);
    assert(p4 != NULL && arena_remaining(&a) == 0);
    assert(arena_alloc(&a, 1, 1) == NULL);

    arena_rewind(&a, m0);
    assert(arena_remaining(&a) == 2048);
    free(raw);
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"

void arena_init(BumpArena *a, void *backing_buf, size_t cap) {
    a->buf = (uint8_t *)backing_buf;
    a->cap = cap;
    a->off = 0;
}

void *arena_alloc(BumpArena *a, size_t size, size_t align) {
    if (!a || !a->buf || align == 0 || (align & (align - 1)) != 0) return NULL;
    uintptr_t cur = (uintptr_t)(a->buf + a->off);
    size_t rem_align = (size_t)(cur & (uintptr_t)(align - 1));
    size_t pad = rem_align == 0 ? 0 : (align - rem_align);
    size_t avail = a->cap - a->off;
    if (pad > avail || size > avail - pad) return NULL;
    void *ptr = a->buf + a->off + pad;
    a->off += pad + size;
    return ptr;
}

size_t arena_mark(const BumpArena *a) { return a ? a->off : 0; }

void arena_rewind(BumpArena *a, size_t mark) {
    if (a && mark <= a->off) a->off = mark;
}

size_t arena_remaining(const BumpArena *a) { return a ? (a->cap - a->off) : 0; }
"""
    tasks.append({"id": "c11_bump_arena", "domain": "allocators", "title": "Overflow-Safe Aligned Bump Arena", "api_h": api, "prompt": _prompt("Overflow-Safe Aligned Bump Arena", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 2. Coalescing Mini-Heap
    api = """#ifndef API_H
#define API_H
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t *base;
    size_t total_size;
} MiniHeap;

int mheap_init(MiniHeap *h, void *buf, size_t buf_size);
void *mheap_alloc(MiniHeap *h, size_t size);
void mheap_free(MiniHeap *h, void *ptr);
size_t mheap_largest_free(const MiniHeap *h);
#endif
"""
    spec = (
        "Implement a self-contained dynamic memory allocator (`MiniHeap`) over a caller-provided static buffer:\n"
        "- `mheap_init(h, buf, buf_size)`: initialize allocator inside `[buf, buf + buf_size)` (aligned internally to 16 bytes). Return 0 on success, -1 if `buf == NULL` or `buf_size < 128`.\n"
        "- `mheap_alloc(h, size)`: allocate a 16-byte-aligned block of at least `size` bytes (if `size == 0`, return `NULL`), splitting oversized free blocks when enough space remains for a new block. Return `NULL` if out of memory.\n"
        "- `mheap_free(h, ptr)`: free a previously allocated pointer (ignore `NULL`), immediately coalescing adjacent free neighbors on BOTH the left and right so repeated alloc/free cycles never fragment permanently.\n"
        "- `mheap_largest_free(h)`: return the maximum payload size (in bytes) currently allocatable in a single `mheap_alloc` call."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_state = 0x123456789ABCDEF0ULL;
static uint64_t next_u64(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}

typedef struct {
    uint8_t *p;
    size_t sz;
    uint8_t tag;
} Slot;

int main(void) {
    uint8_t *mem = (uint8_t *)malloc(65536);
    assert(mem != NULL);
    MiniHeap h;
    assert(mheap_init(&h, mem, 64) == -1);
    assert(mheap_init(&h, mem + 5, 65531) == 0);
    size_t init_free = mheap_largest_free(&h);
    assert(init_free >= 60000);
    assert(mheap_alloc(&h, 0) == NULL);

    /* Allocate 32 blocks, free in reverse & alternating order, verify full coalescing */
    void *ptrs[32];
    for (int i = 0; i < 32; i++) {
        ptrs[i] = mheap_alloc(&h, 1024);
        assert(ptrs[i] != NULL && ((uintptr_t)ptrs[i] % 16) == 0);
        memset(ptrs[i], (uint8_t)(i + 1), 1024);
    }
    for (int i = 0; i < 32; i += 2) mheap_free(&h, ptrs[i]);
    for (int i = 1; i < 32; i += 2) {
        for (int b = 0; b < 1024; b++) assert(((uint8_t *)ptrs[i])[b] == (uint8_t)(i + 1));
        mheap_free(&h, ptrs[i]);
    }
    assert(mheap_largest_free(&h) == init_free);

    /* 5000-op randomized stress fuzz with byte integrity checks */
    Slot slots[64];
    memset(slots, 0, sizeof(slots));
    for (int op = 0; op < 5000; op++) {
        int idx = (int)(next_u64() % 64);
        if (slots[idx].p) {
            for (size_t k = 0; k < slots[idx].sz; k++) {
                assert(slots[idx].p[k] == slots[idx].tag);
            }
            mheap_free(&h, slots[idx].p);
            slots[idx].p = NULL;
            slots[idx].sz = 0;
        } else {
            size_t sz = (size_t)(1 + (next_u64() % 1500));
            uint8_t *p = (uint8_t *)mheap_alloc(&h, sz);
            if (p) {
                assert(((uintptr_t)p % 16) == 0);
                uint8_t tag = (uint8_t)((op * 37 + idx) & 0xFF);
                memset(p, tag, sz);
                slots[idx].p = p;
                slots[idx].sz = sz;
                slots[idx].tag = tag;
            }
        }
    }
    for (int i = 0; i < 64; i++) {
        if (slots[i].p) {
            for (size_t k = 0; k < slots[i].sz; k++) assert(slots[i].p[k] == slots[i].tag);
            mheap_free(&h, slots[i].p);
        }
    }
    assert(mheap_largest_free(&h) == init_free);
    void *big = mheap_alloc(&h, init_free);
    assert(big != NULL);
    mheap_free(&h, big);
    assert(mheap_largest_free(&h) == init_free);
    free(mem);
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"
#include <stdalign.h>

typedef struct BlockHdr {
    size_t size; /* payload size, multiple of 16 */
    int is_free;
    struct BlockHdr *prev;
    struct BlockHdr *next;
} BlockHdr;

#define ALIGN16(x) (((x) + 15u) & ~(size_t)15u)
#define HDR_SZ ALIGN16(sizeof(BlockHdr))

int mheap_init(MiniHeap *h, void *buf, size_t buf_size) {
    if (!h || !buf || buf_size < 128) return -1;
    uintptr_t raw = (uintptr_t)buf;
    uintptr_t aligned = (raw + 15u) & ~(uintptr_t)15u;
    size_t shift = (size_t)(aligned - raw);
    if (shift >= buf_size) return -1;
    size_t usable = (buf_size - shift) & ~(size_t)15u;
    if (usable <= HDR_SZ + 16) return -1;
    h->base = (uint8_t *)aligned;
    h->total_size = usable;
    BlockHdr *b = (BlockHdr *)h->base;
    b->size = usable - HDR_SZ;
    b->is_free = 1;
    b->prev = NULL;
    b->next = NULL;
    return 0;
}

void *mheap_alloc(MiniHeap *h, size_t size) {
    if (!h || !h->base || size == 0 || size > h->total_size) return NULL;
    size_t need = ALIGN16(size);
    if (need < size) return NULL;
    BlockHdr *cur = (BlockHdr *)h->base;
    while (cur) {
        if (cur->is_free && cur->size >= need) {
            if (cur->size >= need + HDR_SZ + 16) {
                BlockHdr *nxt = (BlockHdr *)((uint8_t *)cur + HDR_SZ + need);
                nxt->size = cur->size - need - HDR_SZ;
                nxt->is_free = 1;
                nxt->prev = cur;
                nxt->next = cur->next;
                if (cur->next) cur->next->prev = nxt;
                cur->next = nxt;
                cur->size = need;
            }
            cur->is_free = 0;
            return (uint8_t *)cur + HDR_SZ;
        }
        cur = cur->next;
    }
    return NULL;
}

void mheap_free(MiniHeap *h, void *ptr) {
    if (!h || !ptr) return;
    BlockHdr *b = (BlockHdr *)((uint8_t *)ptr - HDR_SZ);
    b->is_free = 1;
    if (b->next && b->next->is_free) {
        BlockHdr *nx = b->next;
        b->size += HDR_SZ + nx->size;
        b->next = nx->next;
        if (nx->next) nx->next->prev = b;
    }
    if (b->prev && b->prev->is_free) {
        BlockHdr *pr = b->prev;
        pr->size += HDR_SZ + b->size;
        pr->next = b->next;
        if (b->next) b->next->prev = pr;
    }
}

size_t mheap_largest_free(const MiniHeap *h) {
    if (!h || !h->base) return 0;
    size_t best = 0;
    const BlockHdr *cur = (const BlockHdr *)h->base;
    while (cur) {
        if (cur->is_free && cur->size > best) best = cur->size;
        cur = cur->next;
    }
    return best;
}
"""
    tasks.append({"id": "c11_coalescing_heap", "domain": "allocators", "title": "Bidirectional Coalescing Mini-Heap", "api_h": api, "prompt": _prompt("Bidirectional Coalescing Mini-Heap", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 3. O(1) LRU Cache
    api = """#ifndef API_H
#define API_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct LRUCache LRUCache;

LRUCache *lru_create(size_t capacity);
void lru_destroy(LRUCache *c);
bool lru_get(LRUCache *c, uint64_t key, int64_t *out_val);
void lru_put(LRUCache *c, uint64_t key, int64_t val);
size_t lru_size(const LRUCache *c);
#endif
"""
    spec = (
        "Implement an O(1) amortized LRU Cache (`uint64_t -> int64_t`) with strict ASan leak-freedom:\n"
        "- `lru_create(capacity)`: create an LRU cache with max `capacity` entries (`capacity == 0` is allowed and stores nothing).\n"
        "- `lru_get(c, key, out_val)`: if `key` is present, move it to most-recently-used, write its value to `*out_val` (if non-NULL), and return `true`; else return `false`.\n"
        "- `lru_put(c, key, val)`: insert or update `key`, marking it most-recently-used; if inserting exceeds `capacity`, evict the least-recently-used key in O(1).\n"
        "- `lru_destroy(c)`: free all memory (ignore `NULL`).\n"
        "- `lru_size(c)`: return current number of stored entries."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { uint64_t k; int64_t v; uint64_t ts; int used; } Oracle;

static uint64_t rng_s = 0xCAFEBABE1337ULL;
static uint64_t rnd(void) { rng_s = rng_s * 6364136223846793005ULL + 1442695040888963407ULL; return rng_s; }

int main(void) {
    /* Capacity 0 edge case */
    LRUCache *z = lru_create(0);
    assert(z != NULL);
    lru_put(z, 1, 10);
    int64_t v = 0;
    assert(!lru_get(z, 1, &v) && lru_size(z) == 0);
    lru_destroy(z);

    /* Capacity 1 edge case */
    LRUCache *one = lru_create(1);
    lru_put(one, 42, 100);
    assert(lru_get(one, 42, &v) && v == 100);
    lru_put(one, 99, 200);
    assert(!lru_get(one, 42, &v) && lru_get(one, 99, &v) && v == 200 && lru_size(one) == 1);
    lru_destroy(one);

    /* Fuzz cap=32 against exact oracle over 15,000 ops */
    const size_t CAP = 32;
    LRUCache *c = lru_create(CAP);
    Oracle orc[32] = {0};
    uint64_t clock = 1;
    for (int op = 0; op < 15000; op++) {
        uint64_t key = (rnd() % 64) * 0x9E3779B97F4A7C15ULL;
        if ((rnd() & 1) == 0) {
            int found = -1;
            for (size_t i = 0; i < CAP; i++) if (orc[i].used && orc[i].k == key) { found = (int)i; break; }
            int64_t got = 0;
            bool ok = lru_get(c, key, &got);
            assert(ok == (found >= 0));
            if (found >= 0) {
                assert(got == orc[found].v);
                orc[found].ts = clock++;
            }
        } else {
            int64_t val = (int64_t)(rnd() ^ 0x5555AAAAULL);
            lru_put(c, key, val);
            int found = -1, empty = -1, oldest = 0;
            for (size_t i = 0; i < CAP; i++) {
                if (orc[i].used && orc[i].k == key) { found = (int)i; break; }
                if (!orc[i].used && empty < 0) empty = (int)i;
                if (orc[i].used && (!orc[oldest].used || orc[i].ts < orc[oldest].ts)) oldest = (int)i;
            }
            int slot = found >= 0 ? found : (empty >= 0 ? empty : oldest);
            orc[slot].k = key; orc[slot].v = val; orc[slot].ts = clock++; orc[slot].used = 1;
        }
        size_t cnt = 0;
        for (size_t i = 0; i < CAP; i++) if (orc[i].used) cnt++;
        assert(lru_size(c) == cnt);
    }
    lru_destroy(c);
    lru_destroy(NULL);
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"
#include <stdlib.h>

typedef struct Node {
    uint64_t key;
    int64_t val;
    struct Node *prev, *next;
    struct Node *hnext;
} Node;

struct LRUCache {
    size_t cap, size, nbuckets;
    Node **buckets;
    Node *head, *tail;
};

static size_t hash_u64(uint64_t x, size_t mask) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return (size_t)x & mask;
}

static void detach(LRUCache *c, Node *n) {
    if (n->prev) n->prev->next = n->next; else c->head = n->next;
    if (n->next) n->next->prev = n->prev; else c->tail = n->prev;
    n->prev = n->next = NULL;
}

static void push_front(LRUCache *c, Node *n) {
    n->prev = NULL;
    n->next = c->head;
    if (c->head) c->head->prev = n; else c->tail = n;
    c->head = n;
}

LRUCache *lru_create(size_t capacity) {
    LRUCache *c = (LRUCache *)calloc(1, sizeof(LRUCache));
    if (!c) return NULL;
    c->cap = capacity;
    size_t nb = 16;
    while (nb < capacity * 2 && nb < (1u << 24)) nb <<= 1;
    c->nbuckets = nb;
    c->buckets = (Node **)calloc(nb, sizeof(Node *));
    if (!c->buckets) { free(c); return NULL; }
    return c;
}

void lru_destroy(LRUCache *c) {
    if (!c) return;
    Node *cur = c->head;
    while (cur) { Node *nx = cur->next; free(cur); cur = nx; }
    free(c->buckets);
    free(c);
}

static Node *find_node(LRUCache *c, uint64_t key) {
    size_t b = hash_u64(key, c->nbuckets - 1);
    for (Node *n = c->buckets[b]; n; n = n->hnext) if (n->key == key) return n;
    return NULL;
}

bool lru_get(LRUCache *c, uint64_t key, int64_t *out_val) {
    if (!c || c->cap == 0) return false;
    Node *n = find_node(c, key);
    if (!n) return false;
    detach(c, n);
    push_front(c, n);
    if (out_val) *out_val = n->val;
    return true;
}

void lru_put(LRUCache *c, uint64_t key, int64_t val) {
    if (!c || c->cap == 0) return;
    Node *n = find_node(c, key);
    if (n) {
        n->val = val;
        detach(c, n);
        push_front(c, n);
        return;
    }
    if (c->size == c->cap) {
        Node *ev = c->tail;
        detach(c, ev);
        size_t b = hash_u64(ev->key, c->nbuckets - 1);
        Node **pp = &c->buckets[b];
        while (*pp && *pp != ev) pp = &(*pp)->hnext;
        if (*pp) *pp = ev->hnext;
        free(ev);
        c->size--;
    }
    Node *nn = (Node *)calloc(1, sizeof(Node));
    nn->key = key; nn->val = val;
    size_t b = hash_u64(key, c->nbuckets - 1);
    nn->hnext = c->buckets[b];
    c->buckets[b] = nn;
    push_front(c, nn);
    c->size++;
}

size_t lru_size(const LRUCache *c) { return c ? c->size : 0; }
"""
    tasks.append({"id": "c11_lru_cache", "domain": "allocators", "title": "O(1) Intrusive LRU Cache", "api_h": api, "prompt": _prompt("O(1) Intrusive LRU Cache", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 4. Power-of-Two Byte Ring Buffer
    api = """#ifndef API_H
#define API_H
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t *buf;
    size_t cap;  /* power of 2 */
    size_t head; /* monotonic read cursor */
    size_t tail; /* monotonic write cursor */
} ByteRing;

int rb_init(ByteRing *rb, uint8_t *backing, size_t cap);
size_t rb_size(const ByteRing *rb);
size_t rb_free(const ByteRing *rb);
size_t rb_write(ByteRing *rb, const uint8_t *src, size_t len);
size_t rb_read(ByteRing *rb, uint8_t *dst, size_t len);
size_t rb_peek(const ByteRing *rb, uint8_t *dst, size_t len);
size_t rb_skip(ByteRing *rb, size_t len);
#endif
"""
    spec = (
        "Implement a power-of-two wrap-around byte ring buffer (`ByteRing`) using monotonic unsigned `head`/`tail` cursors:\n"
        "- `rb_init`: return 0 if `backing != NULL` and `cap` is a non-zero power of 2, else -1.\n"
        "- `rb_size`: bytes currently stored (`tail - head`, works across wrap-around).\n"
        "- `rb_free`: remaining free bytes (`cap - rb_size`).\n"
        "- `rb_write(rb, src, len)`: write up to `min(len, rb_free)` bytes (handling split wrap-around copy cleanly), return bytes written.\n"
        "- `rb_read(rb, dst, len)`: read & remove up to `min(len, rb_size)` bytes into `dst`, return bytes read.\n"
        "- `rb_peek(rb, dst, len)`: copy up to `min(len, rb_size)` bytes without advancing `head`.\n"
        "- `rb_skip(rb, len)`: discard up to `min(len, rb_size)` bytes by advancing `head`, return bytes skipped."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static uint32_t rng = 0xDEADBEEF;
static uint32_t nxt(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }

int main(void) {
    uint8_t mem[256];
    ByteRing rb;
    assert(rb_init(&rb, mem, 0) == -1);
    assert(rb_init(&rb, mem, 100) == -1);
    assert(rb_init(&rb, mem, 256) == 0);
    assert(rb_size(&rb) == 0 && rb_free(&rb) == 256);

    /* Test unsigned wrap-around near SIZE_MAX */
    rb.head = SIZE_MAX - 10;
    rb.tail = SIZE_MAX - 10;
    uint8_t in[300], out[300], pk[300];
    uint64_t w_seq = 0, r_seq = 0;

    for (int iter = 0; iter < 4000; iter++) {
        size_t wlen = nxt() % 180;
        for (size_t i = 0; i < wlen; i++) in[i] = (uint8_t)((w_seq + i) * 31 + 7);
        size_t wrote = rb_write(&rb, in, wlen);
        assert(wrote <= wlen && rb_size(&rb) <= 256);
        w_seq += wrote;

        size_t plen = nxt() % 180;
        size_t pgot = rb_peek(&rb, pk, plen);
        for (size_t i = 0; i < pgot; i++) assert(pk[i] == (uint8_t)((r_seq + i) * 31 + 7));

        if ((iter & 3) == 0) {
            size_t sk = rb_skip(&rb, pgot);
            assert(sk == pgot);
            r_seq += sk;
        } else {
            size_t rlen = nxt() % 180;
            size_t rgot = rb_read(&rb, out, rlen);
            for (size_t i = 0; i < rgot; i++) assert(out[i] == (uint8_t)((r_seq + i) * 31 + 7));
            r_seq += rgot;
        }
        assert(rb_size(&rb) == (size_t)(w_seq - r_seq));
    }
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"
#include <string.h>

int rb_init(ByteRing *rb, uint8_t *backing, size_t cap) {
    if (!rb || !backing || cap == 0 || (cap & (cap - 1)) != 0) return -1;
    rb->buf = backing; rb->cap = cap; rb->head = 0; rb->tail = 0;
    return 0;
}

size_t rb_size(const ByteRing *rb) { return rb->tail - rb->head; }
size_t rb_free(const ByteRing *rb) { return rb->cap - (rb->tail - rb->head); }

size_t rb_write(ByteRing *rb, const uint8_t *src, size_t len) {
    size_t avail = rb_free(rb);
    if (len > avail) len = avail;
    if (len == 0) return 0;
    size_t mask = rb->cap - 1;
    size_t pos = rb->tail & mask;
    size_t first = rb->cap - pos;
    if (first > len) first = len;
    memcpy(rb->buf + pos, src, first);
    if (len > first) memcpy(rb->buf, src + first, len - first);
    rb->tail += len;
    return len;
}

size_t rb_peek(const ByteRing *rb, uint8_t *dst, size_t len) {
    size_t avail = rb_size(rb);
    if (len > avail) len = avail;
    if (len == 0) return 0;
    size_t mask = rb->cap - 1;
    size_t pos = rb->head & mask;
    size_t first = rb->cap - pos;
    if (first > len) first = len;
    memcpy(dst, rb->buf + pos, first);
    if (len > first) memcpy(dst + first, rb->buf, len - first);
    return len;
}

size_t rb_read(ByteRing *rb, uint8_t *dst, size_t len) {
    size_t n = rb_peek(rb, dst, len);
    rb->head += n;
    return n;
}

size_t rb_skip(ByteRing *rb, size_t len) {
    size_t avail = rb_size(rb);
    if (len > avail) len = avail;
    rb->head += len;
    return len;
}
"""
    tasks.append({"id": "c11_byte_ringbuf", "domain": "datastructures", "title": "Wrap-Around Power-of-Two Byte Ring Buffer", "api_h": api, "prompt": _prompt("Wrap-Around Power-of-Two Byte Ring Buffer", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 5. Indexed Binary Min-Heap
    api = """#ifndef API_H
#define API_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct IndexedMinHeap IndexedMinHeap;

IndexedMinHeap *imh_create(size_t max_id);
void imh_destroy(IndexedMinHeap *h);
bool imh_contains(const IndexedMinHeap *h, size_t id);
size_t imh_size(const IndexedMinHeap *h);
bool imh_push_or_update(IndexedMinHeap *h, size_t id, int64_t key);
bool imh_pop_min(IndexedMinHeap *h, size_t *out_id, int64_t *out_key);
bool imh_remove(IndexedMinHeap *h, size_t id);
#endif
"""
    spec = (
        "Implement an O(log N) Indexed Binary Min-Heap over integer handles `id ∈ [0, max_id)`:\n"
        "- `imh_create(max_id)`: allocate heap supporting handles `0 .. max_id - 1`.\n"
        "- `imh_push_or_update(h, id, key)`: if `id >= max_id` return `false`. If `id` is not in the heap, insert `(id, key)`; if already present, update its key (either smaller or larger) and restore the min-heap invariant in O(log N). Return `true`.\n"
        "- `imh_pop_min(h, out_id, out_key)`: remove and return the element with smallest `key` (ties broken arbitrarily). Return `false` if empty.\n"
        "- `imh_remove(h, id)`: remove `id` from the heap in O(log N) if present and return `true`; else return `false`.\n"
        "- `imh_contains` / `imh_size` / `imh_destroy`."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <stdio.h>

static uint64_t rs = 0x9988776655443322ULL;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

int main(void) {
    const size_t N = 128;
    IndexedMinHeap *h = imh_create(N);
    assert(h != NULL);
    assert(!imh_push_or_update(h, N, 0));
    bool present[128] = {0};
    int64_t keys[128] = {0};
    size_t cnt = 0;

    for (int op = 0; op < 10000; op++) {
        uint64_t r = rnd() % 10;
        if (r < 5) {
            size_t id = (size_t)(rnd() % N);
            int64_t k = (int64_t)(rnd() % 10000) - 5000;
            assert(imh_push_or_update(h, id, k));
            if (!present[id]) { present[id] = true; cnt++; }
            keys[id] = k;
        } else if (r < 8) {
            size_t id = 0; int64_t k = 0;
            bool ok = imh_pop_min(h, &id, &k);
            if (cnt == 0) {
                assert(!ok);
            } else {
                assert(ok && id < N && present[id] && keys[id] == k);
                int64_t best = INT64_MAX;
                for (size_t i = 0; i < N; i++) if (present[i] && keys[i] < best) best = keys[i];
                assert(k == best);
                present[id] = false; cnt--;
            }
        } else {
            size_t id = (size_t)(rnd() % N);
            bool ok = imh_remove(h, id);
            assert(ok == present[id]);
            if (ok) { present[id] = false; cnt--; }
        }
        assert(imh_size(h) == cnt);
    }
    while (cnt > 0) {
        size_t id = 0; int64_t k = 0;
        assert(imh_pop_min(h, &id, &k));
        int64_t best = INT64_MAX;
        for (size_t i = 0; i < N; i++) if (present[i] && keys[i] < best) best = keys[i];
        assert(k == best && present[id]);
        present[id] = false; cnt--;
    }
    assert(!imh_pop_min(h, NULL, NULL));
    imh_destroy(h);
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"
#include <stdlib.h>

struct IndexedMinHeap {
    size_t max_id, size;
    size_t *heap_id;
    size_t *pos; /* SIZE_MAX if absent */
    int64_t *key;
};

static void swap_idx(IndexedMinHeap *h, size_t i, size_t j) {
    size_t a = h->heap_id[i], b = h->heap_id[j];
    h->heap_id[i] = b; h->heap_id[j] = a;
    h->pos[b] = i; h->pos[a] = j;
}

static void sift_up(IndexedMinHeap *h, size_t i) {
    while (i > 0) {
        size_t p = (i - 1) / 2;
        if (h->key[h->heap_id[i]] < h->key[h->heap_id[p]]) { swap_idx(h, i, p); i = p; }
        else break;
    }
}

static void sift_down(IndexedMinHeap *h, size_t i) {
    for (;;) {
        size_t l = 2 * i + 1, r = l + 1, best = i;
        if (l < h->size && h->key[h->heap_id[l]] < h->key[h->heap_id[best]]) best = l;
        if (r < h->size && h->key[h->heap_id[r]] < h->key[h->heap_id[best]]) best = r;
        if (best == i) break;
        swap_idx(h, i, best);
        i = best;
    }
}

IndexedMinHeap *imh_create(size_t max_id) {
    IndexedMinHeap *h = (IndexedMinHeap *)calloc(1, sizeof(IndexedMinHeap));
    if (!h) return NULL;
    h->max_id = max_id;
    size_t n = max_id > 0 ? max_id : 1;
    h->heap_id = (size_t *)malloc(n * sizeof(size_t));
    h->pos = (size_t *)malloc(n * sizeof(size_t));
    h->key = (int64_t *)malloc(n * sizeof(int64_t));
    for (size_t i = 0; i < max_id; i++) h->pos[i] = SIZE_MAX;
    return h;
}

void imh_destroy(IndexedMinHeap *h) {
    if (!h) return;
    free(h->heap_id); free(h->pos); free(h->key); free(h);
}

bool imh_contains(const IndexedMinHeap *h, size_t id) {
    return h && id < h->max_id && h->pos[id] != SIZE_MAX;
}

size_t imh_size(const IndexedMinHeap *h) { return h ? h->size : 0; }

bool imh_push_or_update(IndexedMinHeap *h, size_t id, int64_t key) {
    if (!h || id >= h->max_id) return false;
    if (h->pos[id] == SIZE_MAX) {
        size_t i = h->size++;
        h->heap_id[i] = id;
        h->pos[id] = i;
        h->key[id] = key;
        sift_up(h, i);
    } else {
        int64_t old = h->key[id];
        h->key[id] = key;
        if (key < old) sift_up(h, h->pos[id]);
        else if (key > old) sift_down(h, h->pos[id]);
    }
    return true;
}

bool imh_remove(IndexedMinHeap *h, size_t id) {
    if (!imh_contains(h, id)) return false;
    size_t i = h->pos[id];
    size_t last = --h->size;
    h->pos[id] = SIZE_MAX;
    if (i != last) {
        size_t moved = h->heap_id[last];
        h->heap_id[i] = moved;
        h->pos[moved] = i;
        sift_up(h, i);
        sift_down(h, h->pos[moved]);
    }
    return true;
}

bool imh_pop_min(IndexedMinHeap *h, size_t *out_id, int64_t *out_key) {
    if (!h || h->size == 0) return false;
    size_t id = h->heap_id[0];
    int64_t k = h->key[id];
    imh_remove(h, id);
    if (out_id) *out_id = id;
    if (out_key) *out_key = k;
    return true;
}
"""
    tasks.append({"id": "c11_indexed_minheap", "domain": "datastructures", "title": "Indexed Binary Min-Heap", "api_h": api, "prompt": _prompt("Indexed Binary Min-Heap", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 6. Robin Hood Hash Table (Backward-Shift Delete)
    api = """#ifndef API_H
#define API_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct RHTable RHTable;

RHTable *rh_create(size_t initial_cap);
void rh_destroy(RHTable *t);
bool rh_put(RHTable *t, uint64_t key, int64_t val); /* true if newly inserted, false if updated */
bool rh_get(const RHTable *t, uint64_t key, int64_t *out_val);
bool rh_del(RHTable *t, uint64_t key);
size_t rh_size(const RHTable *t);
#endif
"""
    spec = (
        "Implement an open-addressing **Robin Hood Hash Table** (`uint64_t -> int64_t`) with **backward-shift deletion** (no tombstones) and automatic resizing:\n"
        "- Must support arbitrary 64-bit keys including `0` and `UINT64_MAX`.\n"
        "- `rh_put`: insert or update `key`; return `true` if `key` was newly inserted, `false` if updated.\n"
        "- `rh_get`: lookup `key`, write `*out_val` if found, return `true`/`false`.\n"
        "- `rh_del`: delete `key` using backward-shift so probe sequences remain valid without tombstones; return `true` if deleted, `false` if absent.\n"
        "- Grow automatically when load factor exceeds ~0.75. Zero leaks under ASan."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <stdio.h>

static uint64_t rs = 0xABCDEF0123456789ULL;
static uint64_t rnd(void) { rs = rs * 6364136223846793005ULL + 1ULL; return rs; }

int main(void) {
    RHTable *t = rh_create(8);
    assert(t != NULL);
    /* Edge keys 0 and UINT64_MAX */
    int64_t v = 0;
    assert(rh_put(t, 0, -42));
    assert(rh_put(t, UINT64_MAX, 999));
    assert(!rh_put(t, 0, -43));
    assert(rh_get(t, 0, &v) && v == -43);
    assert(rh_get(t, UINT64_MAX, &v) && v == 999);
    assert(rh_del(t, 0) && !rh_get(t, 0, &v) && rh_size(t) == 1);
    assert(rh_del(t, UINT64_MAX) && rh_size(t) == 0);

    /* 20,000-op stress fuzz across 1024 keys with heavy churn */
    bool pres[1024] = {0};
    int64_t vals[1024] = {0};
    size_t cnt = 0;
    for (int op = 0; op < 20000; op++) {
        size_t idx = (size_t)(rnd() & 1023);
        uint64_t key = (uint64_t)idx * 1000003ULL;
        uint64_t act = rnd() % 3;
        if (act == 0) {
            int64_t nv = (int64_t)rnd();
            bool ins = rh_put(t, key, nv);
            assert(ins == !pres[idx]);
            if (!pres[idx]) { pres[idx] = true; cnt++; }
            vals[idx] = nv;
        } else if (act == 1) {
            int64_t got = 0;
            bool ok = rh_get(t, key, &got);
            assert(ok == pres[idx]);
            if (ok) assert(got == vals[idx]);
        } else {
            bool ok = rh_del(t, key);
            assert(ok == pres[idx]);
            if (ok) { pres[idx] = false; cnt--; }
        }
        assert(rh_size(t) == cnt);
    }
    for (size_t i = 0; i < 1024; i++) {
        uint64_t key = (uint64_t)i * 1000003ULL;
        int64_t got = 0;
        assert(rh_get(t, key, &got) == pres[i]);
        if (pres[i]) assert(got == vals[i]);
    }
    rh_destroy(t);
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"
#include <stdlib.h>

typedef struct {
    uint64_t key;
    int64_t val;
    uint32_t psl; /* 0 = empty, >= 1 = (probe_distance + 1) */
} Slot;

struct RHTable {
    Slot *slots;
    size_t cap;
    size_t size;
};

static size_t hkey(uint64_t x, size_t mask) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return (size_t)x & mask;
}

static size_t next_pow2(size_t n) {
    size_t p = 16;
    while (p < n) p <<= 1;
    return p;
}

RHTable *rh_create(size_t initial_cap) {
    RHTable *t = (RHTable *)calloc(1, sizeof(RHTable));
    t->cap = next_pow2(initial_cap);
    t->slots = (Slot *)calloc(t->cap, sizeof(Slot));
    return t;
}

void rh_destroy(RHTable *t) {
    if (!t) return;
    free(t->slots);
    free(t);
}

static bool insert_no_grow(RHTable *t, uint64_t key, int64_t val) {
    size_t mask = t->cap - 1;
    size_t idx = hkey(key, mask);
    Slot cur = { key, val, 1 };
    for (;;) {
        Slot *s = &t->slots[idx];
        if (s->psl == 0) {
            *s = cur;
            t->size++;
            return true;
        }
        if (s->key == cur.key) {
            s->val = cur.val;
            return false;
        }
        if (s->psl < cur.psl) {
            Slot tmp = *s;
            *s = cur;
            cur = tmp;
        }
        cur.psl++;
        idx = (idx + 1) & mask;
    }
}

static void grow(RHTable *t) {
    Slot *old = t->slots;
    size_t old_cap = t->cap;
    t->cap = old_cap * 2;
    t->slots = (Slot *)calloc(t->cap, sizeof(Slot));
    t->size = 0;
    for (size_t i = 0; i < old_cap; i++) {
        if (old[i].psl > 0) insert_no_grow(t, old[i].key, old[i].val);
    }
    free(old);
}

bool rh_put(RHTable *t, uint64_t key, int64_t val) {
    if ((t->size + 1) * 4 >= t->cap * 3) grow(t);
    return insert_no_grow(t, key, val);
}

bool rh_get(const RHTable *t, uint64_t key, int64_t *out_val) {
    size_t mask = t->cap - 1;
    size_t idx = hkey(key, mask);
    uint32_t psl = 1;
    for (;;) {
        const Slot *s = &t->slots[idx];
        if (s->psl == 0 || psl > s->psl) return false;
        if (s->key == key) {
            if (out_val) *out_val = s->val;
            return true;
        }
        psl++;
        idx = (idx + 1) & mask;
    }
}

bool rh_del(RHTable *t, uint64_t key) {
    size_t mask = t->cap - 1;
    size_t idx = hkey(key, mask);
    uint32_t psl = 1;
    for (;;) {
        Slot *s = &t->slots[idx];
        if (s->psl == 0 || psl > s->psl) return false;
        if (s->key == key) {
            t->size--;
            for (;;) {
                size_t nxt = (idx + 1) & mask;
                if (t->slots[nxt].psl <= 1) {
                    t->slots[idx].psl = 0;
                    return true;
                }
                t->slots[idx] = t->slots[nxt];
                t->slots[idx].psl--;
                idx = nxt;
            }
        }
        psl++;
        idx = (idx + 1) & mask;
    }
}

size_t rh_size(const RHTable *t) { return t ? t->size : 0; }
"""
    tasks.append({"id": "c11_robinhood_ht", "domain": "datastructures", "title": "Robin Hood Hash Table with Backward-Shift Deletion", "api_h": api, "prompt": _prompt("Robin Hood Hash Table with Backward-Shift Deletion", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 7. Varint + ZigZag Codec
    api = """#ifndef API_H
#define API_H
#include <stddef.h>
#include <stdint.h>

/* Returns encoded length (1..10) or 0 if out_cap is too small. */
size_t varint_encode_u64(uint64_t v, uint8_t *out, size_t out_cap);
/* Returns bytes consumed (1..10) on success, or 0 on truncated / overflow / malformed input. */
size_t varint_decode_u64(const uint8_t *in, size_t in_len, uint64_t *out_v);

uint64_t zigzag_encode(int64_t v);
int64_t zigzag_decode(uint64_t u);
size_t varint_encode_s64(int64_t v, uint8_t *out, size_t out_cap);
size_t varint_decode_s64(const uint8_t *in, size_t in_len, int64_t *out_v);
#endif
"""
    spec = (
        "Implement a strict, UB-free LEB128 unsigned/signed (ZigZag) 64-bit varint codec:\n"
        "- `varint_encode_u64`: standard base-128 little-endian encoding (7 payload bits per byte, MSB=1 if more bytes follow). Must never write past `out_cap`; return 0 if `out_cap` is insufficient.\n"
        "- `varint_decode_u64`: decode strictly; return 0 on empty/truncated buffer, on >10 bytes, OR on a 10th byte with value > 1 (overflowing `uint64_t`).\n"
        "- `zigzag_encode(v)` / `zigzag_decode(u)`: UB-free ZigZag mapping (`0->0, -1->1, 1->2, -2->3, ..., INT64_MIN->UINT64_MAX`) with ZERO signed left-shift or signed right-shift UB!\n"
        "- `varint_encode_s64` / `varint_decode_s64`: combine ZigZag + LEB128."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>

int main(void) {
    assert(zigzag_encode(0) == 0 && zigzag_decode(0) == 0);
    assert(zigzag_encode(-1) == 1 && zigzag_decode(1) == -1);
    assert(zigzag_encode(1) == 2 && zigzag_decode(2) == 1);
    assert(zigzag_encode(-2) == 3 && zigzag_decode(3) == -2);
    assert(zigzag_encode(INT64_MAX) == UINT64_MAX - 1);
    assert(zigzag_encode(INT64_MIN) == UINT64_MAX);
    assert(zigzag_decode(UINT64_MAX) == INT64_MIN);
    assert(zigzag_decode(UINT64_MAX - 1) == INT64_MAX);

    uint64_t cases[] = {0, 1, 127, 128, 16383, 16384, (1ULL << 32) - 1, 1ULL << 32, (1ULL << 63) - 1, 1ULL << 63, UINT64_MAX};
    uint8_t buf[16];
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        size_t n = varint_encode_u64(cases[i], buf, sizeof(buf));
        assert(n >= 1 && n <= 10);
        if (n > 1) assert(varint_encode_u64(cases[i], buf, n - 1) == 0);
        uint64_t dec = 12345;
        assert(varint_decode_u64(buf, n, &dec) == n && dec == cases[i]);
        if (n > 1) assert(varint_decode_u64(buf, n - 1, &dec) == 0);
    }
    /* Reject 10th-byte overflow (> 0x01) */
    uint8_t bad10[10] = {0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x02};
    uint64_t out = 0;
    assert(varint_decode_u64(bad10, 10, &out) == 0);
    uint8_t bad11[11] = {0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x81,0x00};
    assert(varint_decode_u64(bad11, 11, &out) == 0);
    assert(varint_decode_u64(bad10, 0, &out) == 0);

    int64_t scases[] = {0, -1, 1, -64, 64, -1000000, 1000000, INT64_MIN, INT64_MAX, INT64_MIN + 1};
    for (size_t i = 0; i < sizeof(scases) / sizeof(scases[0]); i++) {
        size_t n = varint_encode_s64(scases[i], buf, sizeof(buf));
        assert(n >= 1 && n <= 10);
        int64_t sdec = 0;
        assert(varint_decode_s64(buf, n, &sdec) == n && sdec == scases[i]);
    }
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"

size_t varint_encode_u64(uint64_t v, uint8_t *out, size_t out_cap) {
    uint8_t tmp[10];
    size_t n = 0;
    do {
        uint8_t b = (uint8_t)(v & 0x7Fu);
        v >>= 7;
        if (v) b |= 0x80u;
        tmp[n++] = b;
    } while (v);
    if (n > out_cap || !out) return 0;
    for (size_t i = 0; i < n; i++) out[i] = tmp[i];
    return n;
}

size_t varint_decode_u64(const uint8_t *in, size_t in_len, uint64_t *out_v) {
    if (!in || in_len == 0) return 0;
    uint64_t acc = 0;
    for (size_t i = 0; i < in_len && i < 10; i++) {
        uint8_t b = in[i];
        if (i == 9 && b > 1u) return 0;
        acc |= (uint64_t)(b & 0x7Fu) << (i * 7);
        if ((b & 0x80u) == 0) {
            if (out_v) *out_v = acc;
            return i + 1;
        }
    }
    return 0;
}

uint64_t zigzag_encode(int64_t v) {
    uint64_t uv = (uint64_t)v;
    uint64_t mask = (uint64_t)-(uv >> 63);
    return (uv << 1) ^ mask;
}

int64_t zigzag_decode(uint64_t u) {
    uint64_t res = (u >> 1) ^ (uint64_t)-(u & 1ULL);
    return (int64_t)res;
}

size_t varint_encode_s64(int64_t v, uint8_t *out, size_t out_cap) {
    return varint_encode_u64(zigzag_encode(v), out, out_cap);
}

size_t varint_decode_s64(const uint8_t *in, size_t in_len, int64_t *out_v) {
    uint64_t u = 0;
    size_t n = varint_decode_u64(in, in_len, &u);
    if (n == 0) return 0;
    if (out_v) *out_v = zigzag_decode(u);
    return n;
}
"""
    tasks.append({"id": "c11_varint_zigzag", "domain": "codecs", "title": "UB-Free LEB128 Varint & ZigZag Codec", "api_h": api, "prompt": _prompt("UB-Free LEB128 Varint & ZigZag Codec", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 8. Strict RFC 3629 UTF-8 Validator & Codec
    api = """#ifndef API_H
#define API_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Decode one codepoint at buf[0..len-1]. Returns bytes consumed (1..4) or 0 on invalid UTF-8. */
size_t utf8_decode_one(const uint8_t *buf, size_t len, uint32_t *out_cp);
/* Encode one scalar value cp into out[0..out_cap-1]. Returns bytes written (1..4) or 0 if invalid cp or small buf. */
size_t utf8_encode_one(uint32_t cp, uint8_t *out, size_t out_cap);
/* Validate entire buffer; if valid and out_count != NULL, write number of codepoints. */
bool utf8_validate(const uint8_t *buf, size_t len, size_t *out_count);
#endif
"""
    spec = (
        "Implement a strict RFC 3629 UTF-8 decoder, encoder, and validator:\n"
        "- Reject ALL overlong encodings (e.g., `C0 80`, `E0 80 80`, `F0 80 80 80`).\n"
        "- Reject ALL UTF-16 surrogates (`U+D800 .. U+DFFF`, e.g., `ED A0 80`).\n"
        "- Reject codepoints `> U+10FFFF` (e.g., `F4 90 80 80`, `F5 .. FF`).\n"
        "- Reject truncated multi-byte sequences and stray continuation bytes (`80..BF`).\n"
        "- `utf8_encode_one` must also reject surrogates and `> 0x10FFFF` and check `out_cap`."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    /* Exhaustive round-trip across boundary codepoints */
    uint32_t valid_cps[] = {0, 0x7F, 0x80, 0x7FF, 0x800, 0xD7FF, 0xE000, 0xFFFF, 0x10000, 0x1F680, 0x10FFFF};
    uint8_t buf[8];
    for (size_t i = 0; i < sizeof(valid_cps) / sizeof(valid_cps[0]); i++) {
        uint32_t cp = valid_cps[i];
        size_t n = utf8_encode_one(cp, buf, sizeof(buf));
        assert(n >= 1 && n <= 4);
        assert(utf8_encode_one(cp, buf, n - 1) == 0);
        uint32_t dec = 0xFFFFFFFFu;
        assert(utf8_decode_one(buf, n, &dec) == n && dec == cp);
        if (n > 1) assert(utf8_decode_one(buf, n - 1, &dec) == 0);
    }
    /* Reject invalid codepoints in encoder */
    assert(utf8_encode_one(0xD800, buf, 4) == 0);
    assert(utf8_encode_one(0xDFFF, buf, 4) == 0);
    assert(utf8_encode_one(0x110000, buf, 4) == 0);

    /* Reject invalid byte sequences */
    const uint8_t bad1[] = {0x80};
    const uint8_t bad2[] = {0xC0, 0x80};           /* overlong NUL */
    const uint8_t bad3[] = {0xC1, 0xBF};           /* overlong 0x7F */
    const uint8_t bad4[] = {0xE0, 0x9F, 0xBF};     /* overlong 0x7FF */
    const uint8_t bad5[] = {0xED, 0xA0, 0x80};     /* surrogate D800 */
    const uint8_t bad6[] = {0xED, 0xBF, 0xBF};     /* surrogate DFFF */
    const uint8_t bad7[] = {0xF0, 0x8F, 0xBF, 0xBF}; /* overlong FFFF */
    const uint8_t bad8[] = {0xF4, 0x90, 0x80, 0x80}; /* > 10FFFF */
    const uint8_t bad9[] = {0xF5, 0x80, 0x80, 0x80};
    const uint8_t bad10[] = {0xE2, 0x82};          /* truncated euro */
    assert(!utf8_validate(bad1, sizeof(bad1), NULL));
    assert(!utf8_validate(bad2, sizeof(bad2), NULL));
    assert(!utf8_validate(bad3, sizeof(bad3), NULL));
    assert(!utf8_validate(bad4, sizeof(bad4), NULL));
    assert(!utf8_validate(bad5, sizeof(bad5), NULL));
    assert(!utf8_validate(bad6, sizeof(bad6), NULL));
    assert(!utf8_validate(bad7, sizeof(bad7), NULL));
    assert(!utf8_validate(bad8, sizeof(bad8), NULL));
    assert(!utf8_validate(bad9, sizeof(bad9), NULL));
    assert(!utf8_validate(bad10, sizeof(bad10), NULL));

    /* Mixed valid string with embedded NUL */
    const uint8_t mixed[] = {'H', 0x00, 0xC3, 0xA9, 0xE2, 0x82, 0xAC, 0xF0, 0x9F, 0x9A, 0x80};
    size_t cnt = 0;
    assert(utf8_validate(mixed, sizeof(mixed), &cnt) && cnt == 5);
    assert(utf8_validate(mixed, 0, &cnt) && cnt == 0);
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"

static bool is_cont(uint8_t b) { return (b & 0xC0u) == 0x80u; }

size_t utf8_decode_one(const uint8_t *buf, size_t len, uint32_t *out_cp) {
    if (!buf || len == 0) return 0;
    uint8_t b0 = buf[0];
    if (b0 < 0x80u) {
        if (out_cp) *out_cp = b0;
        return 1;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (len < 2 || !is_cont(buf[1])) return 0;
        if (out_cp) *out_cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(buf[1] & 0x3Fu);
        return 2;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (len < 3 || !is_cont(buf[1]) || !is_cont(buf[2])) return 0;
        if (b0 == 0xE0u && buf[1] < 0xA0u) return 0;
        if (b0 == 0xEDu && buf[1] >= 0xA0u) return 0; /* surrogates */
        if (out_cp) *out_cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(buf[1] & 0x3Fu) << 6) | (uint32_t)(buf[2] & 0x3Fu);
        return 3;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (len < 4 || !is_cont(buf[1]) || !is_cont(buf[2]) || !is_cont(buf[3])) return 0;
        if (b0 == 0xF0u && buf[1] < 0x90u) return 0;
        if (b0 == 0xF4u && buf[1] >= 0x90u) return 0;
        if (out_cp) *out_cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(buf[1] & 0x3Fu) << 12) | ((uint32_t)(buf[2] & 0x3Fu) << 6) | (uint32_t)(buf[3] & 0x3Fu);
        return 4;
    }
    return 0;
}

size_t utf8_encode_one(uint32_t cp, uint8_t *out, size_t out_cap) {
    if (!out || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) return 0;
    if (cp <= 0x7Fu) {
        if (out_cap < 1) return 0;
        out[0] = (uint8_t)cp; return 1;
    }
    if (cp <= 0x7FFu) {
        if (out_cap < 2) return 0;
        out[0] = (uint8_t)(0xC0u | (cp >> 6));
        out[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 2;
    }
    if (cp <= 0xFFFFu) {
        if (out_cap < 3) return 0;
        out[0] = (uint8_t)(0xE0u | (cp >> 12));
        out[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 3;
    }
    if (out_cap < 4) return 0;
    out[0] = (uint8_t)(0xF0u | (cp >> 18));
    out[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
    out[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
    out[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
    return 4;
}

bool utf8_validate(const uint8_t *buf, size_t len, size_t *out_count) {
    size_t i = 0, cnt = 0;
    while (i < len) {
        size_t n = utf8_decode_one(buf + i, len - i, NULL);
        if (n == 0) return false;
        i += n; cnt++;
    }
    if (out_count) *out_count = cnt;
    return true;
}
"""
    tasks.append({"id": "c11_utf8_validator", "domain": "codecs", "title": "Strict RFC 3629 UTF-8 Validator & Codec", "api_h": api, "prompt": _prompt("Strict RFC 3629 UTF-8 Validator & Codec", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 9. Arbitrary-Width LSB Bitstream Reader/Writer
    api = """#ifndef API_H
#define API_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t *buf;
    size_t cap;
    size_t byte_pos;
    uint64_t accum;
    unsigned bit_cnt;
} BitWriter;

typedef struct {
    const uint8_t *buf;
    size_t len;
    size_t byte_pos;
    uint64_t accum;
    unsigned bit_cnt;
} BitReader;

void bitw_init(BitWriter *w, uint8_t *buf, size_t cap);
bool bitw_put(BitWriter *w, uint64_t val, unsigned nbits); /* nbits in 1..56 */
bool bitw_flush(BitWriter *w, size_t *out_bytes);

void bitr_init(BitReader *r, const uint8_t *buf, size_t len);
bool bitr_get(BitReader *r, unsigned nbits, uint64_t *out_val); /* nbits in 1..56 */
#endif
"""
    spec = (
        "Implement a little-endian (LSB-first) arbitrary-width bitstream writer and reader supporting `nbits ∈ [1..56]`:\n"
        "- `bitw_put(w, val, nbits)`: mask `val` to its lowest `nbits` bits and append LSB-first. Return `false` if `nbits == 0 || nbits > 56` or if flushing bytes would overflow `w->cap`.\n"
        "- `bitw_flush(w, out_bytes)`: flush any remaining partial byte (zero-padded in the upper bits), write total bytes written to `*out_bytes`, return `false` on overflow.\n"
        "- `bitr_get(r, nbits, out_val)`: read the next `nbits` bits LSB-first into `*out_val`. Return `false` if `nbits == 0 || nbits > 56` or fewer than `nbits` bits remain in `[buf, buf + len)`."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <stdio.h>

static uint64_t rs = 0x1029384756AABBCCULL;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

int main(void) {
    uint8_t buf[4096];
    BitWriter w;
    bitw_init(&w, buf, sizeof(buf));
    assert(!bitw_put(&w, 1, 0));
    assert(!bitw_put(&w, 1, 57));

    unsigned widths[600];
    uint64_t vals[600];
    for (int i = 0; i < 600; i++) {
        widths[i] = (unsigned)(1 + (rnd() % 56));
        uint64_t mask = (1ULL << widths[i]) - 1ULL;
        vals[i] = rnd() & mask;
        assert(bitw_put(&w, vals[i] | (~mask), widths[i])); /* verify masking of upper bits */
    }
    size_t nbytes = 0;
    assert(bitw_flush(&w, &nbytes) && nbytes > 0 && nbytes <= sizeof(buf));

    BitReader r;
    bitr_init(&r, buf, nbytes);
    assert(!bitr_get(&r, 0, NULL));
    assert(!bitr_get(&r, 57, NULL));
    for (int i = 0; i < 600; i++) {
        uint64_t got = 0;
        assert(bitr_get(&r, widths[i], &got));
        assert(got == vals[i]);
    }
    /* Past end fails cleanly */
    uint64_t extra = 0;
    assert(!bitr_get(&r, 9, &extra));

    /* Tiny capacity overflow test */
    uint8_t tiny[2];
    bitw_init(&w, tiny, 2);
    assert(bitw_put(&w, 0xFFF, 12));
    assert(!bitw_put(&w, 0xFF, 8)); /* 20 bits > 16 bits */
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"

void bitw_init(BitWriter *w, uint8_t *buf, size_t cap) {
    w->buf = buf; w->cap = cap; w->byte_pos = 0; w->accum = 0; w->bit_cnt = 0;
}

bool bitw_put(BitWriter *w, uint64_t val, unsigned nbits) {
    if (!w || nbits == 0 || nbits > 56) return false;
    size_t total_bits = w->byte_pos * 8 + w->bit_cnt + nbits;
    if ((total_bits + 7) / 8 > w->cap) return false;
    uint64_t mask = (1ULL << nbits) - 1ULL;
    w->accum |= (val & mask) << w->bit_cnt;
    w->bit_cnt += nbits;
    while (w->bit_cnt >= 8) {
        w->buf[w->byte_pos++] = (uint8_t)(w->accum & 0xFFu);
        w->accum >>= 8;
        w->bit_cnt -= 8;
    }
    return true;
}

bool bitw_flush(BitWriter *w, size_t *out_bytes) {
    if (!w) return false;
    if (w->bit_cnt > 0) {
        if (w->byte_pos >= w->cap) return false;
        w->buf[w->byte_pos++] = (uint8_t)(w->accum & 0xFFu);
        w->accum = 0;
        w->bit_cnt = 0;
    }
    if (out_bytes) *out_bytes = w->byte_pos;
    return true;
}

void bitr_init(BitReader *r, const uint8_t *buf, size_t len) {
    r->buf = buf; r->len = len; r->byte_pos = 0; r->accum = 0; r->bit_cnt = 0;
}

bool bitr_get(BitReader *r, unsigned nbits, uint64_t *out_val) {
    if (!r || nbits == 0 || nbits > 56) return false;
    while (r->bit_cnt < nbits) {
        if (r->byte_pos >= r->len) return false;
        r->accum |= (uint64_t)r->buf[r->byte_pos++] << r->bit_cnt;
        r->bit_cnt += 8;
    }
    uint64_t mask = (1ULL << nbits) - 1ULL;
    if (out_val) *out_val = r->accum & mask;
    r->accum >>= nbits;
    r->bit_cnt -= nbits;
    return true;
}
"""
    tasks.append({"id": "c11_bitstream_rw", "domain": "codecs", "title": "Arbitrary-Width LSB Bitstream Reader & Writer", "api_h": api, "prompt": _prompt("Arbitrary-Width LSB Bitstream Reader & Writer", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 10. Non-Backtracking Shell Glob Matcher
    api = """#ifndef API_H
#define API_H
#include <stdbool.h>

bool glob_match(const char *pattern, const char *text);
#endif
"""
    spec = (
        "Implement a **worst-case O(N·M) (no exponential backtracking!)** shell glob matcher:\n"
        "- `*` matches any sequence of 0 or more characters.\n"
        "- `?` matches any single character.\n"
        "- `[...]` character class supporting literals (`[abc]`), ranges (`[a-z]`), negation (`[!a-z]` or `[^a-z]`), and escaped chars inside/outside classes (`\\*`, `\\?`, `\\[`, `\\\\`). If a `[` is unclosed, treat it as a literal `[`.\n"
        "- Must handle adversarial inputs like `a*a*a*a*a*a*a*a*a*a*a*b` against 500 `'a'`s in milliseconds (no exponential recursion)."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    assert(glob_match("", ""));
    assert(glob_match("*", ""));
    assert(glob_match("***", "hello"));
    assert(!glob_match("?", ""));
    assert(glob_match("h?llo", "hello"));
    assert(glob_match("foo*.c", "foobar.c"));
    assert(!glob_match("foo*.c", "foobar.h"));
    assert(glob_match("[a-z][0-9]", "k7"));
    assert(!glob_match("[a-z][0-9]", "K7"));
    assert(glob_match("[!0-9]*", "abc123"));
    assert(!glob_match("[!0-9]*", "1abc"));
    assert(glob_match("[^a-c]?", "dx"));
    assert(!glob_match("[^a-c]?", "ax"));
    assert(glob_match("a\\*b\\?c", "a*b?c"));
    assert(!glob_match("a\\*b\\?c", "axb?c"));
    assert(glob_match("[unclosed", "[unclosed"));

    /* Adversarial ReDoS-style glob that destroys naive backtracking */
    char pat[128], txt[512];
    int pi = 0;
    for (int i = 0; i < 30; i++) { pat[pi++] = '*'; pat[pi++] = 'a'; }
    pat[pi++] = '*'; pat[pi++] = 'b'; pat[pi] = '\0';
    memset(txt, 'a', 400);
    txt[400] = '\0';
    assert(!glob_match(pat, txt));
    txt[399] = 'b';
    assert(glob_match(pat, txt));
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"
#include <stddef.h>

static bool match_class(const char *p, char c, size_t *consumed) {
    size_t i = 1;
    bool neg = false;
    if (p[i] == '!' || p[i] == '^') { neg = true; i++; }
    bool matched = false;
    bool closed = false;
    bool first = true;
    while (p[i] != '\0') {
        if (p[i] == ']' && !first) { closed = true; i++; break; }
        first = false;
        char lo = p[i];
        if (lo == '\\' && p[i + 1] != '\0') { i++; lo = p[i]; }
        i++;
        if (p[i] == '-' && p[i + 1] != '\0' && p[i + 1] != ']') {
            i++;
            char hi = p[i];
            if (hi == '\\' && p[i + 1] != '\0') { i++; hi = p[i]; }
            i++;
            if ((unsigned char)c >= (unsigned char)lo && (unsigned char)c <= (unsigned char)hi) matched = true;
        } else {
            if (c == lo) matched = true;
        }
    }
    if (!closed) { *consumed = 1; return c == '['; }
    *consumed = i;
    return neg ? !matched : matched;
}

bool glob_match(const char *p, const char *s) {
    const char *star_p = NULL, *star_s = NULL;
    while (*s != '\0') {
        if (*p == '*') {
            while (*p == '*') p++;
            star_p = p;
            star_s = s;
        } else if (*p == '?') {
            p++; s++;
        } else if (*p == '[') {
            size_t adv = 0;
            if (match_class(p, *s, &adv)) { p += adv; s++; }
            else if (star_p) { p = star_p; s = ++star_s; }
            else return false;
        } else if (*p == '\\' && p[1] != '\0') {
            if (p[1] == *s) { p += 2; s++; }
            else if (star_p) { p = star_p; s = ++star_s; }
            else return false;
        } else if (*p == *s) {
            p++; s++;
        } else if (star_p) {
            p = star_p; s = ++star_s;
        } else {
            return false;
        }
    }
    while (*p == '*') p++;
    return *p == '\0';
}
"""
    tasks.append({"id": "c11_glob_match", "domain": "parsers", "title": "Linear-Time Non-Backtracking Shell Glob Matcher", "api_h": api, "prompt": _prompt("Linear-Time Non-Backtracking Shell Glob Matcher", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 11. Checked int64 Arithmetic Expression Evaluator
    api = """#ifndef API_H
#define API_H
#include <stdint.h>

typedef enum {
    EXPR_OK = 0,
    EXPR_ERR_SYNTAX = 1,
    EXPR_ERR_DIVZERO = 2,
    EXPR_ERR_OVERFLOW = 3
} ExprStatus;

ExprStatus expr_eval(const char *input, int64_t *out_val);
#endif
"""
    spec = (
        "Implement a recursive-descent / Pratt arithmetic expression parser & evaluator over `int64_t` with ZERO signed-overflow UB:\n"
        "- Operators (lowest to highest precedence):\n"
        "  1. `+`, `-` (left-associative)\n"
        "  2. `*`, `/`, `%` (left-associative, C truncation toward zero)\n"
        "  3. Unary `+`, `-` (binds looser than `^`, so `-2^2 == -4`, while `2^-3` is invalid negative exponent → `EXPR_ERR_SYNTAX`)\n"
        "  4. `^` integer exponentiation (right-associative, e.g. `2^3^2 == 512`, `0^0 == 1`, negative exponent → `EXPR_ERR_SYNTAX`)\n"
        "  5. Parentheses `(...)` and decimal integer literals (ignore ASCII whitespace).\n"
        "- Strictly check EVERY operation (`+`, `-`, `*`, `/`, `%`, unary `-`, `^`, and literal parsing) for signed `int64_t` overflow (including `INT64_MIN / -1`, `INT64_MIN % -1`, `-INT64_MIN`) and return `EXPR_ERR_OVERFLOW` without triggering UBSan!\n"
        "- Division or modulo by zero returns `EXPR_ERR_DIVZERO`. Malformed/empty/trailing tokens return `EXPR_ERR_SYNTAX`."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>

int main(void) {
    int64_t v = 0;
    assert(expr_eval("1 + 2 * 3", &v) == EXPR_OK && v == 7);
    assert(expr_eval("(1 + 2) * (4 - 7)", &v) == EXPR_OK && v == -9);
    assert(expr_eval("2 ^ 3 ^ 2", &v) == EXPR_OK && v == 512);
    assert(expr_eval("-2 ^ 2", &v) == EXPR_OK && v == -4);
    assert(expr_eval("(-2) ^ 2", &v) == EXPR_OK && v == 4);
    assert(expr_eval("--5 + +3", &v) == EXPR_OK && v == 8);
    assert(expr_eval("17 / 5 * 5 + 17 % 5", &v) == EXPR_OK && v == 17);
    assert(expr_eval("0 ^ 0", &v) == EXPR_OK && v == 1);
    assert(expr_eval("9223372036854775807", &v) == EXPR_OK && v == INT64_MAX);
    assert(expr_eval("-9223372036854775807 - 1", &v) == EXPR_OK && v == INT64_MIN);

    /* Errors without UB */
    assert(expr_eval("9223372036854775807 + 1", &v) == EXPR_ERR_OVERFLOW);
    assert(expr_eval("(-9223372036854775807 - 1) / -1", &v) == EXPR_ERR_OVERFLOW);
    assert(expr_eval("(-9223372036854775807 - 1) % -1", &v) == EXPR_ERR_OVERFLOW);
    assert(expr_eval("-(-9223372036854775807 - 1)", &v) == EXPR_ERR_OVERFLOW);
    assert(expr_eval("2 ^ 63", &v) == EXPR_ERR_OVERFLOW);
    assert(expr_eval("10 / (3 - 3)", &v) == EXPR_ERR_DIVZERO);
    assert(expr_eval("10 % 0", &v) == EXPR_ERR_DIVZERO);
    assert(expr_eval("", &v) == EXPR_ERR_SYNTAX);
    assert(expr_eval("1 + * 2", &v) == EXPR_ERR_SYNTAX);
    assert(expr_eval("(1 + 2", &v) == EXPR_ERR_SYNTAX);
    assert(expr_eval("1 2", &v) == EXPR_ERR_SYNTAX);
    assert(expr_eval("2 ^ -1", &v) == EXPR_ERR_SYNTAX);
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"
#include <ctype.h>
#include <limits.h>
#include <stdbool.h>

typedef struct { const char *p; ExprStatus err; } Parser;

static void skip_ws(Parser *ps) { while (*ps->p && isspace((unsigned char)*ps->p)) ps->p++; }

static bool chk_add(int64_t a, int64_t b, int64_t *r) { return !__builtin_add_overflow(a, b, r); }
static bool chk_sub(int64_t a, int64_t b, int64_t *r) { return !__builtin_sub_overflow(a, b, r); }
static bool chk_mul(int64_t a, int64_t b, int64_t *r) { return !__builtin_mul_overflow(a, b, r); }

static int64_t parse_expr(Parser *ps);
static int64_t parse_unary(Parser *ps);

static int64_t parse_primary(Parser *ps) {
    skip_ws(ps);
    if (*ps->p == '(') {
        ps->p++;
        int64_t v = parse_expr(ps);
        if (ps->err) return 0;
        skip_ws(ps);
        if (*ps->p != ')') { ps->err = EXPR_ERR_SYNTAX; return 0; }
        ps->p++;
        return v;
    }
    if (!isdigit((unsigned char)*ps->p)) { ps->err = EXPR_ERR_SYNTAX; return 0; }
    uint64_t acc = 0;
    while (isdigit((unsigned char)*ps->p)) {
        unsigned d = (unsigned)(*ps->p - '0');
        if (acc > ((uint64_t)INT64_MAX - d) / 10ULL) { ps->err = EXPR_ERR_OVERFLOW; return 0; }
        acc = acc * 10ULL + d;
        ps->p++;
    }
    return (int64_t)acc;
}

static int64_t parse_pow(Parser *ps) {
    int64_t base = parse_primary(ps);
    if (ps->err) return 0;
    skip_ws(ps);
    if (*ps->p == '^') {
        ps->p++;
        int64_t exp = parse_unary(ps);
        if (ps->err) return 0;
        if (exp < 0) { ps->err = EXPR_ERR_SYNTAX; return 0; }
        int64_t res = 1, b = base;
        uint64_t e = (uint64_t)exp;
        while (e > 0) {
            if (e & 1ULL) {
                if (!chk_mul(res, b, &res)) { ps->err = EXPR_ERR_OVERFLOW; return 0; }
            }
            e >>= 1;
            if (e > 0) {
                if (!chk_mul(b, b, &b)) { ps->err = EXPR_ERR_OVERFLOW; return 0; }
            }
        }
        return res;
    }
    return base;
}

static int64_t parse_unary(Parser *ps) {
    skip_ws(ps);
    if (*ps->p == '+') { ps->p++; return parse_unary(ps); }
    if (*ps->p == '-') {
        ps->p++;
        int64_t v = parse_unary(ps);
        if (ps->err) return 0;
        if (v == INT64_MIN) { ps->err = EXPR_ERR_OVERFLOW; return 0; }
        return -v;
    }
    return parse_pow(ps);
}

static int64_t parse_mul(Parser *ps) {
    int64_t lhs = parse_unary(ps);
    while (!ps->err) {
        skip_ws(ps);
        char op = *ps->p;
        if (op != '*' && op != '/' && op != '%') break;
        ps->p++;
        int64_t rhs = parse_unary(ps);
        if (ps->err) return 0;
        if (op == '*') {
            if (!chk_mul(lhs, rhs, &lhs)) { ps->err = EXPR_ERR_OVERFLOW; return 0; }
        } else {
            if (rhs == 0) { ps->err = EXPR_ERR_DIVZERO; return 0; }
            if (lhs == INT64_MIN && rhs == -1) { ps->err = EXPR_ERR_OVERFLOW; return 0; }
            lhs = (op == '/') ? (lhs / rhs) : (lhs % rhs);
        }
    }
    return lhs;
}

static int64_t parse_expr(Parser *ps) {
    int64_t lhs = parse_mul(ps);
    while (!ps->err) {
        skip_ws(ps);
        char op = *ps->p;
        if (op != '+' && op != '-') break;
        ps->p++;
        int64_t rhs = parse_mul(ps);
        if (ps->err) return 0;
        bool ok = (op == '+') ? chk_add(lhs, rhs, &lhs) : chk_sub(lhs, rhs, &lhs);
        if (!ok) { ps->err = EXPR_ERR_OVERFLOW; return 0; }
    }
    return lhs;
}

ExprStatus expr_eval(const char *input, int64_t *out_val) {
    if (!input) return EXPR_ERR_SYNTAX;
    Parser ps = { input, EXPR_OK };
    int64_t v = parse_expr(&ps);
    if (ps.err) return ps.err;
    skip_ws(&ps);
    if (*ps.p != '\0') return EXPR_ERR_SYNTAX;
    if (out_val) *out_val = v;
    return EXPR_OK;
}
"""
    tasks.append({"id": "c11_expr_eval", "domain": "parsers", "title": "Overflow-Safe int64 Expression Evaluator", "api_h": api, "prompt": _prompt("Overflow-Safe int64 Expression Evaluator", spec, api), "harness_c": harness, "ref_c": ref})

    # ------------------------------------------------------------------ 12. Aho-Corasick Multi-Pattern Matcher
    api = """#ifndef API_H
#define API_H
#include <stddef.h>
#include <stdint.h>

typedef struct ACAutomaton ACAutomaton;

ACAutomaton *ac_create(void);
int ac_add_pattern(ACAutomaton *ac, const uint8_t *pat, size_t len); /* returns 0 on ok, -1 on err */
int ac_build(ACAutomaton *ac); /* finalize failure links, returns 0 on ok */
uint64_t ac_count_matches(const ACAutomaton *ac, const uint8_t *text, size_t len);
void ac_destroy(ACAutomaton *ac);
#endif
"""
    spec = (
        "Implement a full binary-safe (arbitrary `uint8_t`, alphabet 256) **Aho-Corasick** multi-pattern automaton:\n"
        "- `ac_add_pattern(ac, pat, len)`: add a pattern of `len > 0` bytes (duplicate patterns should BOTH be counted if added twice; ignore/reject `len == 0` with -1).\n"
        "- `ac_build(ac)`: construct BFS failure links + accumulated match counts (dictionary suffix sums) so querying runs in O(len(text)).\n"
        "- `ac_count_matches(ac, text, len)`: return total number of overlapping pattern occurrences in `text`.\n"
        "- `ac_destroy(ac)`: free all heap allocations cleanly (zero ASan leaks)."
    )
    harness = r"""#include "api.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static uint64_t naive_count(const char **pats, size_t np, const uint8_t *txt, size_t tlen) {
    uint64_t tot = 0;
    for (size_t i = 0; i < np; i++) {
        size_t pl = strlen(pats[i]);
        for (size_t pos = 0; pos + pl <= tlen; pos++) {
            if (memcmp(txt + pos, pats[i], pl) == 0) tot++;
        }
    }
    return tot;
}

int main(void) {
    const char *pats[] = {"he", "she", "his", "hers", "he", "a", "aa", "aaa", "ab", "bab"};
    size_t np = sizeof(pats) / sizeof(pats[0]);
    ACAutomaton *ac = ac_create();
    assert(ac != NULL);
    assert(ac_add_pattern(ac, (const uint8_t *)"", 0) == -1);
    for (size_t i = 0; i < np; i++) {
        assert(ac_add_pattern(ac, (const uint8_t *)pats[i], strlen(pats[i])) == 0);
    }
    assert(ac_build(ac) == 0);

    const char *texts[] = {"ushers", "ahishers", "aaaaababa", "", "xyz", "shehershehisaaaa"};
    for (size_t i = 0; i < sizeof(texts) / sizeof(texts[0]); i++) {
        const uint8_t *t = (const uint8_t *)texts[i];
        size_t tl = strlen(texts[i]);
        assert(ac_count_matches(ac, t, tl) == naive_count(pats, np, t, tl));
    }
    ac_destroy(ac);

    /* Binary pattern with embedded NUL */
    ACAutomaton *bin = ac_create();
    const uint8_t p1[] = {0x00, 0xFF, 0x00};
    const uint8_t p2[] = {0xFF, 0x00};
    assert(ac_add_pattern(bin, p1, 3) == 0);
    assert(ac_add_pattern(bin, p2, 2) == 0);
    assert(ac_build(bin) == 0);
    const uint8_t btxt[] = {0x00, 0xFF, 0x00, 0xFF, 0x00};
    assert(ac_count_matches(bin, btxt, sizeof(btxt)) == 4);
    ac_destroy(bin);
    printf("PASS\n");
    return 0;
}
"""
    ref = r"""#include "api.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
    int next[256];
    int fail;
    uint64_t out_cnt;
} ACNode;

struct ACAutomaton {
    ACNode *nodes;
    size_t size, cap;
};

static int new_node(ACAutomaton *ac) {
    if (ac->size == ac->cap) {
        size_t ncap = ac->cap ? ac->cap * 2 : 64;
        ACNode *nn = (ACNode *)realloc(ac->nodes, ncap * sizeof(ACNode));
        if (!nn) return -1;
        ac->nodes = nn;
        ac->cap = ncap;
    }
    int id = (int)ac->size++;
    memset(&ac->nodes[id], 0, sizeof(ACNode));
    for (int c = 0; c < 256; c++) ac->nodes[id].next[c] = -1;
    return id;
}

ACAutomaton *ac_create(void) {
    ACAutomaton *ac = (ACAutomaton *)calloc(1, sizeof(ACAutomaton));
    if (!ac) return NULL;
    if (new_node(ac) < 0) { free(ac); return NULL; }
    return ac;
}

int ac_add_pattern(ACAutomaton *ac, const uint8_t *pat, size_t len) {
    if (!ac || !pat || len == 0) return -1;
    int cur = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t c = pat[i];
        int nxt = ac->nodes[cur].next[c];
        if (nxt < 0) {
            nxt = new_node(ac);
            if (nxt < 0) return -1;
            ac->nodes[cur].next[c] = nxt;
        }
        cur = nxt;
    }
    ac->nodes[cur].out_cnt++;
    return 0;
}

int ac_build(ACAutomaton *ac) {
    if (!ac) return -1;
    int *q = (int *)malloc(ac->size * sizeof(int));
    if (!q) return -1;
    size_t qh = 0, qt = 0;
    for (int c = 0; c < 256; c++) {
        int v = ac->nodes[0].next[c];
        if (v >= 0) {
            ac->nodes[v].fail = 0;
            q[qt++] = v;
        } else {
            ac->nodes[0].next[c] = 0;
        }
    }
    while (qh < qt) {
        int u = q[qh++];
        int f = ac->nodes[u].fail;
        ac->nodes[u].out_cnt += ac->nodes[f].out_cnt;
        for (int c = 0; c < 256; c++) {
            int v = ac->nodes[u].next[c];
            if (v >= 0) {
                ac->nodes[v].fail = ac->nodes[f].next[c];
                q[qt++] = v;
            } else {
                ac->nodes[u].next[c] = ac->nodes[f].next[c];
            }
        }
    }
    free(q);
    return 0;
}

uint64_t ac_count_matches(const ACAutomaton *ac, const uint8_t *text, size_t len) {
    if (!ac || (!text && len > 0)) return 0;
    int cur = 0;
    uint64_t tot = 0;
    for (size_t i = 0; i < len; i++) {
        cur = ac->nodes[cur].next[text[i]];
        tot += ac->nodes[cur].out_cnt;
    }
    return tot;
}

void ac_destroy(ACAutomaton *ac) {
    if (!ac) return;
    free(ac->nodes);
    free(ac);
}
"""
    tasks.append({"id": "c11_aho_corasick", "domain": "parsers", "title": "Binary-Safe Aho-Corasick Multi-Pattern Automaton", "api_h": api, "prompt": _prompt("Binary-Safe Aho-Corasick Multi-Pattern Automaton", spec, api), "harness_c": harness, "ref_c": ref})

    return tasks
