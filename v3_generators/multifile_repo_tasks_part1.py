#!/usr/bin/env python3
"""Part 1 (12 unique, 100% MIT, 0-overlap with Agentic19) Multi-File Python Repo Bugfix Tasks.

Every task has:
  - 2-3 source files with 2 subtle interacting bugs across files
  - Public reproduction test file (included in workspace for `run_tests`)
  - Hidden grading tests (run AFTER `finish` to verify true generalization)
  - Gold reference patches verified to flip 0/12 -> 12/12!
"""
from __future__ import annotations

from typing import Any

TASKS_PART1: list[dict[str, Any]] = [
    # 1. WAL codec + replay store
    {
        "task_id": "wal_checkpoint_replay",
        "title": "WAL CRC framing, partial-tail truncation & checkpoint replay",
        "problem": "Fix the write-ahead log (`wal/codec.py` and `wal/store.py`) so truncated tail frames are cleanly ignored on recovery, corrupted mid-log frames raise ValueError, and checkpoint compaction preserves tombstones for deleted keys.",
        "files": {
            "wal/__init__.py": "",
            "wal/codec.py": '''import json, struct, zlib

HEADER = struct.Struct(">II")  # (length, crc32)

def encode_frame(record: dict) -> bytes:
    payload = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    return HEADER.pack(len(payload), crc) + payload

def decode_frames(blob: bytes) -> list[dict]:
    out = []
    pos = 0
    n = len(blob)
    while pos < n:
        if n - pos < HEADER.size:
            raise ValueError("truncated header")  # BUG 1: should ignore torn tail
        length, expected_crc = HEADER.unpack_from(blob, pos)
        pos += HEADER.size
        if n - pos < length:
            raise ValueError("truncated payload")  # BUG 1: should ignore torn tail
        payload = blob[pos : pos + length]
        pos += length
        actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            # BUG 2: silently skips corrupt mid-log frame instead of raising
            continue
        out.append(json.loads(payload.decode("utf-8")))
    return out
''',
            "wal/store.py": '''from wal.codec import encode_frame, decode_frames

class WALStore:
    def __init__(self):
        self.log = bytearray()
        self.data: dict[str, object] = {}

    def put(self, key: str, value: object) -> None:
        self.log.extend(encode_frame({"op": "put", "k": key, "v": value}))
        self.data[key] = value

    def delete(self, key: str) -> None:
        self.log.extend(encode_frame({"op": "del", "k": key}))
        self.data.pop(key, None)

    def recover(self, raw: bytes) -> dict[str, object]:
        state: dict[str, object] = {}
        for rec in decode_frames(raw):
            if rec["op"] == "put":
                state[rec["k"]] = rec["v"]
            elif rec["op"] == "del":
                state.pop(rec["k"], None)
        self.data = state
        return dict(state)

    def compact(self) -> bytes:
        # BUG 3: re-emits raw log instead of minimal live snapshot, or drops ordering
        new_log = bytearray()
        for k in sorted(self.data):
            new_log.extend(encode_frame({"op": "put", "k": k, "v": self.data[k]}))
        # BUG: forgets to update self.log to new_log!
        return bytes(new_log)
''',
            "tests/test_wal.py": '''import pytest
from wal.codec import encode_frame, decode_frames
from wal.store import WALStore

def test_torn_tail_ignored():
    raw = encode_frame({"op": "put", "k": "a", "v": 1}) + encode_frame({"op": "put", "k": "b", "v": 2})[:-3]
    recs = decode_frames(raw)
    assert recs == [{"op": "put", "k": "a", "v": 1}]

def test_mid_corruption_raises():
    f1 = bytearray(encode_frame({"op": "put", "k": "a", "v": 1}))
    f1[-1] ^= 0xFF
    f2 = encode_frame({"op": "put", "k": "b", "v": 2})
    with pytest.raises(ValueError):
        decode_frames(bytes(f1) + f2)

def test_compact_replaces_log():
    s = WALStore()
    s.put("a", 1)
    s.put("b", 2)
    s.delete("a")
    comp = s.compact()
    assert bytes(s.log) == comp
    s2 = WALStore()
    assert s2.recover(bytes(s.log)) == {"b": 2}
''',
        },
        "gold_edits": [
            ("wal/codec.py", '        if n - pos < HEADER.size:\n            raise ValueError("truncated header")  # BUG 1: should ignore torn tail\n        length, expected_crc = HEADER.unpack_from(blob, pos)\n        pos += HEADER.size\n        if n - pos < length:\n            raise ValueError("truncated payload")  # BUG 1: should ignore torn tail\n        payload = blob[pos : pos + length]\n        pos += length\n        actual_crc = zlib.crc32(payload) & 0xFFFFFFFF\n        if actual_crc != expected_crc:\n            # BUG 2: silently skips corrupt mid-log frame instead of raising\n            continue',
             '        if n - pos < HEADER.size:\n            break\n        length, expected_crc = HEADER.unpack_from(blob, pos)\n        pos += HEADER.size\n        if n - pos < length:\n            break\n        payload = blob[pos : pos + length]\n        pos += length\n        actual_crc = zlib.crc32(payload) & 0xFFFFFFFF\n        if actual_crc != expected_crc:\n            raise ValueError("crc mismatch")'),
            ("wal/store.py", '        # BUG: forgets to update self.log to new_log!\n        return bytes(new_log)',
             '        self.log = new_log\n        return bytes(new_log)'),
        ],
        "hidden_tests": '''
def test_hidden_torn_header_and_reopen():
    from wal.codec import encode_frame, decode_frames
    from wal.store import WALStore
    raw = encode_frame({"op": "put", "k": "x", "v": [1, 2]}) + b"\\x00\\x01"
    assert decode_frames(raw) == [{"op": "put", "k": "x", "v": [1, 2]}]
    s = WALStore()
    for i in range(10):
        s.put(f"k{i}", i)
    for i in range(0, 10, 2):
        s.delete(f"k{i}")
    s.compact()
    assert len(decode_frames(bytes(s.log))) == 5
    s2 = WALStore()
    assert s2.recover(bytes(s.log)) == {f"k{i}": i for i in range(1, 10, 2)}
''',
    },

    # 2. Aho-Corasick multi-pattern matcher
    {
        "task_id": "aho_corasick_multipattern",
        "title": "Aho-Corasick failure links, dict-suffix outputs & overlapping matches",
        "problem": "Fix the Aho-Corasick automaton (`ac/trie.py` and `ac/matcher.py`) so dictionary suffix links propagate outputs properly and overlapping / substring patterns are all reported in `(start, end, pattern)` order.",
        "files": {
            "ac/__init__.py": "",
            "ac/trie.py": '''from collections import deque

class Node:
    __slots__ = ("children", "fail", "outputs")
    def __init__(self):
        self.children: dict[str, "Node"] = {}
        self.fail: "Node | None" = None
        self.outputs: list[str] = []

def build_automaton(patterns: list[str]) -> Node:
    root = Node()
    root.fail = root
    for pat in patterns:
        if not pat:
            continue
        cur = root
        for ch in pat:
            if ch not in cur.children:
                cur.children[ch] = Node()
            cur = cur.children[ch]
        if pat not in cur.outputs:
            cur.outputs.append(pat)

    q = deque()
    for ch, child in root.children.items():
        child.fail = root
        q.append(child)

    while q:
        node = q.popleft()
        for ch, child in node.children.items():
            f = node.fail
            while f is not root and ch not in f.children:
                f = f.fail
            child.fail = f.children[ch] if ch in f.children else root
            # BUG 1: forgets to merge child.fail.outputs into child.outputs!
            q.append(child)
    return root
''',
            "ac/matcher.py": '''from ac.trie import build_automaton

def find_all(text: str, patterns: list[str]) -> list[tuple[int, int, str]]:
    root = build_automaton(patterns)
    cur = root
    hits: list[tuple[int, int, str]] = []
    for i, ch in enumerate(text):
        while cur is not root and ch not in cur.children:
            cur = cur.fail
        cur = cur.children[ch] if ch in cur.children else root
        for pat in cur.outputs:
            # BUG 2: off-by-one start/end indices
            hits.append((i - len(pat), i, pat))
    hits.sort(key=lambda t: (t[0], t[1], t[2]))
    return hits
''',
            "tests/test_ac.py": '''from ac.matcher import find_all

def test_overlapping_and_substrings():
    hits = find_all("ushers", ["he", "she", "his", "hers"])
    assert hits == [(1, 4, "she"), (2, 4, "he"), (2, 6, "hers")]

def test_nested_suffix():
    hits = find_all("ababa", ["aba", "ba", "a"])
    assert (0, 3, "aba") in hits
    assert (1, 3, "ba") in hits
    assert (2, 5, "aba") in hits
    assert (4, 5, "a") in hits
''',
        },
        "gold_edits": [
            ("ac/trie.py", '            # BUG 1: forgets to merge child.fail.outputs into child.outputs!\n            q.append(child)',
             '            child.outputs.extend(child.fail.outputs)\n            q.append(child)'),
            ("ac/matcher.py", '            # BUG 2: off-by-one start/end indices\n            hits.append((i - len(pat), i, pat))',
             '            hits.append((i - len(pat) + 1, i + 1, pat))'),
        ],
        "hidden_tests": '''
def test_hidden_ac_edge_cases():
    from ac.matcher import find_all
    assert find_all("aaaa", ["aa", "aaa"]) == [(0, 2, "aa"), (0, 3, "aaa"), (1, 3, "aa"), (1, 4, "aaa"), (2, 4, "aa")]
    assert find_all("xyz", ["a", ""]) == []
''',
    },

    # 3. LSM-tree memtable & compaction with tombstones
    {
        "task_id": "lsm_memtable_compaction",
        "title": "LSM-tree tombstone shadowing & bottom-level compaction",
        "problem": "Fix the mini LSM-tree (`lsm/sstable.py` and `lsm/engine.py`) so newer SSTables shadow older ones, tombstones prevent stale reads from older levels, and bottom-level compaction drops tombstones cleanly while non-bottom preserves them.",
        "files": {
            "lsm/__init__.py": "",
            "lsm/sstable.py": '''TOMBSTONE = object()

class SSTable:
    def __init__(self, entries: list[tuple[str, object]], gen: int):
        # Sorted by key
        self.entries = sorted(entries, key=lambda kv: kv[0])
        self.index = {k: v for k, v in self.entries}
        self.gen = gen

    def get(self, key: str):
        return self.index.get(key, None)

def merge_tables(tables: list[SSTable], *, drop_tombstones: bool) -> SSTable:
    # BUG 1: iterates oldest-to-newest incorrectly when gens are unsorted, and always drops tombstones!
    merged: dict[str, object] = {}
    for tbl in tables:
        for k, v in tbl.entries:
            merged[k] = v
    items = [(k, v) for k, v in merged.items() if v is not TOMBSTONE]
    max_gen = max((t.gen for t in tables), default=0)
    return SSTable(items, gen=max_gen)
''',
            "lsm/engine.py": '''from lsm.sstable import SSTable, TOMBSTONE, merge_tables

class LSMEngine:
    def __init__(self, flush_limit: int = 4):
        self.flush_limit = flush_limit
        self.mem: dict[str, object] = {}
        self.l0: list[SSTable] = []
        self.l1: list[SSTable] = []
        self._gen = 0

    def put(self, key: str, val: object) -> None:
        self.mem[key] = val
        if len(self.mem) >= self.flush_limit:
            self.flush()

    def delete(self, key: str) -> None:
        self.mem[key] = TOMBSTONE
        if len(self.mem) >= self.flush_limit:
            self.flush()

    def flush(self) -> None:
        if not self.mem:
            return
        self._gen += 1
        self.l0.append(SSTable(list(self.mem.items()), gen=self._gen))
        self.mem.clear()

    def get(self, key: str):
        if key in self.mem:
            v = self.mem[key]
            return None if v is TOMBSTONE else v
        # BUG 2: scans l0 oldest-first instead of newest-first, and doesn't stop on TOMBSTONE!
        for tbl in self.l0 + self.l1:
            v = tbl.get(key)
            if v is not None and v is not TOMBSTONE:
                return v
        return None

    def compact_l0_to_l1(self) -> None:
        if not self.l0:
            return
        all_t = self.l1 + self.l0
        self.l1 = [merge_tables(all_t, drop_tombstones=True)]
        self.l0 = []
''',
            "tests/test_lsm.py": '''from lsm.engine import LSMEngine
from lsm.sstable import SSTable, TOMBSTONE, merge_tables

def test_tombstone_shadows_older_sstable():
    db = LSMEngine(flush_limit=2)
    db.put("a", 1)
    db.put("b", 2)  # flushes l0[0]
    db.delete("a")
    db.put("c", 3)  # flushes l0[1] with tombstone for "a"
    assert db.get("a") is None
    assert db.get("b") == 2

def test_merge_preserves_tombstone_when_not_bottom():
    t1 = SSTable([("a", 1)], gen=1)
    t2 = SSTable([("a", TOMBSTONE)], gen=2)
    m = merge_tables([t2, t1], drop_tombstones=False)
    assert m.get("a") is TOMBSTONE

def test_compact_drops_deleted():
    db = LSMEngine(flush_limit=2)
    db.put("a", 1)
    db.put("b", 2)
    db.delete("a")
    db.put("b", 20)
    db.compact_l0_to_l1()
    assert db.get("a") is None
    assert db.get("b") == 20
    assert "a" not in db.l1[0].index
''',
        },
        "gold_edits": [
            ("lsm/sstable.py", '    # BUG 1: iterates oldest-to-newest incorrectly when gens are unsorted, and always drops tombstones!\n    merged: dict[str, object] = {}\n    for tbl in tables:\n        for k, v in tbl.entries:\n            merged[k] = v\n    items = [(k, v) for k, v in merged.items() if v is not TOMBSTONE]',
             '    merged: dict[str, object] = {}\n    for tbl in sorted(tables, key=lambda t: t.gen):\n        for k, v in tbl.entries:\n            merged[k] = v\n    items = [(k, v) for k, v in merged.items() if (not drop_tombstones or v is not TOMBSTONE)]'),
            ("lsm/engine.py", '        # BUG 2: scans l0 oldest-first instead of newest-first, and doesn\'t stop on TOMBSTONE!\n        for tbl in self.l0 + self.l1:\n            v = tbl.get(key)\n            if v is not None and v is not TOMBSTONE:\n                return v',
             '        for tbl in list(reversed(self.l0)) + list(reversed(self.l1)):\n            if key in tbl.index:\n                v = tbl.index[key]\n                return None if v is TOMBSTONE else v'),
        ],
        "hidden_tests": '''
def test_hidden_lsm_overwrite_and_reinsert():
    from lsm.engine import LSMEngine
    db = LSMEngine(flush_limit=2)
    db.put("k", 1)
    db.put("x", 0)
    db.delete("k")
    db.put("y", 0)
    assert db.get("k") is None
    db.put("k", 99)
    db.flush()
    assert db.get("k") == 99
    db.compact_l0_to_l1()
    assert db.get("k") == 99
''',
    },

    # 4. Double-entry multi-currency accounting ledger
    {
        "task_id": "double_entry_ledger_fx",
        "title": "Double-entry ledger minor-unit rounding & atomic rollback",
        "problem": "Fix the double-entry accounting ledger (`ledger/money.py` and `ledger/journal.py`) so currency conversion uses exact integer half-even rounding in minor units, unbalanced journals are rejected atomically, and per-account balances net debits minus credits accurately.",
        "files": {
            "ledger/__init__.py": "",
            "ledger/money.py": '''from decimal import Decimal, ROUND_HALF_EVEN

MINOR_EXP = {"USD": 2, "EUR": 2, "JPY": 0, "KWD": 3}

def to_minor(amount_str: str, ccy: str) -> int:
    exp = MINOR_EXP[ccy]
    # BUG 1: float multiplication causes precision drift!
    return int(round(float(amount_str) * (10 ** exp)))

def convert_minor(minor: int, src_ccy: str, dst_ccy: str, rate_str: str) -> int:
    src_major = Decimal(minor) / (Decimal(10) ** MINOR_EXP[src_ccy])
    dst_major = src_major * Decimal(rate_str)
    # BUG 2: truncates instead of ROUND_HALF_EVEN
    return int(dst_major * (Decimal(10) ** MINOR_EXP[dst_ccy]))
''',
            "ledger/journal.py": '''from collections import defaultdict

class Journal:
    def __init__(self):
        self.entries: list[dict] = []
        self.balances: dict[tuple[str, str], int] = defaultdict(int)

    def post(self, tx_id: str, lines: list[tuple[str, str, int]]) -> None:
        """lines: list of (account, ccy, signed_minor) where debits > 0, credits < 0."""
        if not lines:
            raise ValueError("empty journal")
        # BUG 3: mutates balances BEFORE validating per-currency zero-sum!
        for acct, ccy, amt in lines:
            self.balances[(acct, ccy)] += amt
        by_ccy: dict[str, int] = defaultdict(int)
        for _, ccy, amt in lines:
            by_ccy[ccy] += amt
        for ccy, total in by_ccy.items():
            if total != 0:
                raise ValueError(f"unbalanced {ccy}: {total}")
        self.entries.append({"id": tx_id, "lines": list(lines)})

    def balance(self, account: str, ccy: str) -> int:
        return self.balances[(account, ccy)]
''',
            "tests/test_ledger.py": '''import pytest
from ledger.money import to_minor, convert_minor
from ledger.journal import Journal

def test_exact_decimal_and_half_even():
    assert to_minor("19.99", "USD") == 1999
    assert to_minor("1.005", "KWD") == 1005
    # 10.00 USD * 0.925 -> 9.25 EUR (925); 1.00 USD * 1.005 -> 100.5 -> 100 (half-even)
    assert convert_minor(100, "USD", "EUR", "1.005") == 100
    assert convert_minor(100, "USD", "EUR", "1.015") == 102

def test_unbalanced_journal_is_atomic():
    j = Journal()
    j.post("t1", [("cash", "USD", 500), ("rev", "USD", -500)])
    with pytest.raises(ValueError):
        j.post("t2", [("cash", "USD", 100), ("rev", "USD", -90)])
    assert j.balance("cash", "USD") == 500
    assert j.balance("rev", "USD") == -500
''',
        },
        "gold_edits": [
            ("ledger/money.py", '    # BUG 1: float multiplication causes precision drift!\n    return int(round(float(amount_str) * (10 ** exp)))',
             '    d = Decimal(amount_str) * (Decimal(10) ** exp)\n    return int(d.to_integral_value(rounding=ROUND_HALF_EVEN))'),
            ("ledger/money.py", '    # BUG 2: truncates instead of ROUND_HALF_EVEN\n    return int(dst_major * (Decimal(10) ** MINOR_EXP[dst_ccy]))',
             '    scaled = dst_major * (Decimal(10) ** MINOR_EXP[dst_ccy])\n    return int(scaled.to_integral_value(rounding=ROUND_HALF_EVEN))'),
            ("ledger/journal.py", '        # BUG 3: mutates balances BEFORE validating per-currency zero-sum!\n        for acct, ccy, amt in lines:\n            self.balances[(acct, ccy)] += amt\n        by_ccy: dict[str, int] = defaultdict(int)\n        for _, ccy, amt in lines:\n            by_ccy[ccy] += amt\n        for ccy, total in by_ccy.items():\n            if total != 0:\n                raise ValueError(f"unbalanced {ccy}: {total}")',
             '        by_ccy: dict[str, int] = defaultdict(int)\n        for _, ccy, amt in lines:\n            by_ccy[ccy] += amt\n        for ccy, total in by_ccy.items():\n            if total != 0:\n                raise ValueError(f"unbalanced {ccy}: {total}")\n        for acct, ccy, amt in lines:\n            self.balances[(acct, ccy)] += amt'),
        ],
        "hidden_tests": '''
def test_hidden_fx_and_multiccy():
    import pytest
    from ledger.money import to_minor, convert_minor
    from ledger.journal import Journal
    assert to_minor("1234567890123.45", "USD") == 123456789012345
    assert convert_minor(1000, "JPY", "USD", "0.00665") == 665
    j = Journal()
    j.post("fx1", [("usd_cash", "USD", -1000), ("fx_usd", "USD", 1000), ("eur_cash", "EUR", 920), ("fx_eur", "EUR", -920)])
    assert j.balance("eur_cash", "EUR") == 920
    with pytest.raises(ValueError):
        j.post("bad", [("usd_cash", "USD", 100), ("eur_cash", "EUR", -100)])
    assert j.balance("usd_cash", "USD") == -1000
''',
    },

    # 5. Canonical Huffman bitstream codec
    {
        "task_id": "huffman_canonical_bitstream",
        "title": "Canonical Huffman bit-packing, single-symbol input & MSB decode",
        "problem": "Fix the canonical Huffman encoder/decoder (`huff/bits.py` and `huff/codec.py`) so single-symbol inputs encode/decode cleanly, canonical code lengths assign MSB-first bit strings without trailing-padding corruption, and round-trips match byte-for-byte.",
        "files": {
            "huff/__init__.py": "",
            "huff/bits.py": '''class BitWriter:
    def __init__(self):
        self.buf = bytearray()
        self.cur = 0
        self.nbits = 0

    def write_bits(self, val: int, width: int) -> None:
        for shift in range(width - 1, -1, -1):
            self.cur = (self.cur << 1) | ((val >> shift) & 1)
            self.nbits += 1
            if self.nbits == 8:
                self.buf.append(self.cur)
                self.cur = 0
                self.nbits = 0

    def finish(self) -> bytes:
        if self.nbits > 0:
            # BUG 1: forgets to left-shift remaining bits to MSB!
            self.buf.append(self.cur)
        return bytes(self.buf)

class BitReader:
    def __init__(self, data: bytes):
        self.data = data
        self.byte_pos = 0
        self.bit_pos = 0

    def read_bit(self) -> int:
        if self.byte_pos >= len(self.data):
            raise EOFError("end of bitstream")
        b = (self.data[self.byte_pos] >> (7 - self.bit_pos)) & 1
        self.bit_pos += 1
        if self.bit_pos == 8:
            self.bit_pos = 0
            self.byte_pos += 1
        return b
''',
            "huff/codec.py": '''import heapq
from collections import Counter
from huff.bits import BitWriter, BitReader

def build_code_lengths(data: bytes) -> dict[int, int]:
    if not data:
        return {}
    freq = Counter(data)
    if len(freq) == 1:
        sym = next(iter(freq))
        # BUG 2: assigns 0-bit code length for single unique symbol!
        return {sym: 0}
    heap = [[w, [sym, 0]] for sym, w in sorted(freq.items())]
    heapq.heapify(heap)
    while len(heap) > 1:
        lo = heapq.heappop(heap)
        hi = heapq.heappop(heap)
        for pair in lo[1:]:
            pair[1] += 1
        for pair in hi[1:]:
            pair[1] += 1
        heapq.heappush(heap, [lo[0] + hi[0]] + lo[1:] + hi[1:])
    return {sym: depth for sym, depth in heap[0][1:]}

def canonical_codes(lengths: dict[int, int]) -> dict[int, tuple[int, int]]:
    items = sorted(lengths.items(), key=lambda kv: (kv[1], kv[0]))
    codes: dict[int, tuple[int, int]] = {}
    code = 0
    prev_len = 0
    for sym, clen in items:
        code <<= (clen - prev_len)
        codes[sym] = (code, clen)
        code += 1
        prev_len = clen
    return codes

def compress(data: bytes) -> tuple[dict[int, int], int, bytes]:
    lengths = build_code_lengths(data)
    codes = canonical_codes(lengths)
    bw = BitWriter()
    for b in data:
        val, width = codes[b]
        bw.write_bits(val, width)
    return lengths, len(data), bw.finish()

def decompress(lengths: dict[int, int], orig_len: int, payload: bytes) -> bytes:
    if orig_len == 0:
        return b""
    codes = canonical_codes(lengths)
    rev = {(val, width): sym for sym, (val, width) in codes.items()}
    br = BitReader(payload)
    out = bytearray()
    while len(out) < orig_len:
        cur = 0
        width = 0
        while True:
            cur = (cur << 1) | br.read_bit()
            width += 1
            if (cur, width) in rev:
                out.append(rev[(cur, width)])
                break
    return bytes(out)
''',
            "tests/test_huff.py": '''from huff.codec import compress, decompress

def test_roundtrip_text():
    raw = b"abracadabra! canonical huffman test 12345"
    lengths, n, packed = compress(raw)
    assert decompress(lengths, n, packed) == raw

def test_single_symbol():
    raw = b"AAAAAAA"
    lengths, n, packed = compress(raw)
    assert lengths == {65: 1}
    assert decompress(lengths, n, packed) == raw
''',
        },
        "gold_edits": [
            ("huff/bits.py", '        if self.nbits > 0:\n            # BUG 1: forgets to left-shift remaining bits to MSB!\n            self.buf.append(self.cur)',
             '        if self.nbits > 0:\n            self.buf.append(self.cur << (8 - self.nbits))'),
            ("huff/codec.py", '        # BUG 2: assigns 0-bit code length for single unique symbol!\n        return {sym: 0}',
             '        return {sym: 1}'),
        ],
        "hidden_tests": '''
def test_hidden_huff_various():
    from huff.codec import compress, decompress
    for raw in [b"", b"z", b"ab", bytes(range(64)) * 3, b"0" * 17 + b"1" * 3]:
        l, n, p = compress(raw)
        assert decompress(l, n, p) == raw
''',
    },

    # 6. HTTP/1.1 incremental chunked transfer-encoding decoder
    {
        "task_id": "http_chunked_trailer_parser",
        "title": "Incremental HTTP/1.1 chunked decoder with extensions & trailers",
        "problem": "Fix the streaming HTTP/1.1 chunked body decoder (`http_dec/chunked.py` and `http_dec/trailers.py`) so chunk extensions (`;ext=val`) are ignored when parsing hex sizes, partial reads across arbitrary byte splits work seamlessly, and trailer headers after the zero chunk are parsed case-insensitively.",
        "files": {
            "http_dec/__init__.py": "",
            "http_dec/trailers.py": '''def parse_trailers(raw: bytes) -> dict[str, str]:
    out: dict[str, str] = {}
    if not raw:
        return out
    for line in raw.split(b"\\r\\n"):
        if not line:
            continue
        if b":" not in line:
            raise ValueError(f"bad trailer: {line!r}")
        k, v = line.split(b":", 1)
        # BUG 1: preserves original key casing instead of lowercasing, and forgets strip
        out[k.decode("ascii")] = v.decode("ascii")
    return out
''',
            "http_dec/chunked.py": '''from http_dec.trailers import parse_trailers

class ChunkedDecoder:
    def __init__(self):
        self.buf = bytearray()
        self.body = bytearray()
        self.trailers: dict[str, str] = {}
        self.done = False
        self._need_data = None  # None when reading size line

    def feed(self, chunk: bytes) -> None:
        if self.done:
            return
        self.buf.extend(chunk)
        while True:
            if self._need_data is None:
                idx = self.buf.find(b"\\r\\n")
                if idx == -1:
                    return
                size_line = bytes(self.buf[:idx])
                del self.buf[: idx + 2]
                # BUG 2: fails when chunk extensions `;foo=bar` are present!
                size = int(size_line.strip(), 16)
                if size == 0:
                    # Read trailer section terminated by empty line (\\r\\n or ...\\r\\n\\r\\n)
                    # BUG 3: doesn't wait if trailer terminator hasn't arrived yet!
                    if self.buf.startswith(b"\\r\\n"):
                        del self.buf[:2]
                        self.done = True
                        return
                    end = self.buf.find(b"\\r\\n\\r\\n")
                    if end == -1:
                        return
                    raw_tr = bytes(self.buf[:end])
                    del self.buf[: end + 4]
                    self.trailers = parse_trailers(raw_tr)
                    self.done = True
                    return
                self._need_data = size
            else:
                need = self._need_data
                if len(self.buf) < need + 2:
                    return
                self.body.extend(self.buf[:need])
                if self.buf[need : need + 2] != b"\\r\\n":
                    raise ValueError("missing CRLF after chunk data")
                del self.buf[: need + 2]
                self._need_data = None
''',
            "tests/test_chunked.py": '''from http_dec.chunked import ChunkedDecoder

def test_extensions_and_trailers():
    wire = b"5;ext=1\\r\\nHello\\r\\n6\\r\\n World\\r\\n0\\r\\nX-Checksum: abc123\\r\\n\\r\\n"
    dec = ChunkedDecoder()
    for i in range(0, len(wire), 3):
        dec.feed(wire[i : i + 3])
    assert dec.done
    assert bytes(dec.body) == b"Hello World"
    assert dec.trailers == {"x-checksum": "abc123"}

def test_zero_chunk_split_across_feeds():
    dec = ChunkedDecoder()
    dec.feed(b"4\\r\\nWiki\\r\\n0\\r\\nX-A: 1\\r\\n")
    assert not dec.done
    dec.feed(b"\\r\\n")
    assert dec.done
    assert bytes(dec.body) == b"Wiki"
    assert dec.trailers == {"x-a": "1"}
''',
        },
        "gold_edits": [
            ("http_dec/trailers.py", '        # BUG 1: preserves original key casing instead of lowercasing, and forgets strip\n        out[k.decode("ascii")] = v.decode("ascii")',
             '        out[k.decode("ascii").strip().lower()] = v.decode("ascii").strip()'),
            ("http_dec/chunked.py", '                # BUG 2: fails when chunk extensions `;foo=bar` are present!\n                size = int(size_line.strip(), 16)\n                if size == 0:\n                    # Read trailer section terminated by empty line (\\r\\n or ...\\r\\n\\r\\n)\n                    # BUG 3: doesn\'t wait if trailer terminator hasn\'t arrived yet!\n                    if self.buf.startswith(b"\\r\\n"):\n                        del self.buf[:2]\n                        self.done = True\n                        return\n                    end = self.buf.find(b"\\r\\n\\r\\n")\n                    if end == -1:\n                        return\n                    raw_tr = bytes(self.buf[:end])\n                    del self.buf[: end + 4]\n                    self.trailers = parse_trailers(raw_tr)\n                    self.done = True\n                    return\n                self._need_data = size',
             '                size_part = size_line.split(b";", 1)[0].strip()\n                size = int(size_part, 16)\n                if size == 0:\n                    self._need_data = -1\n                else:\n                    self._need_data = size\n            elif self._need_data == -1:\n                if self.buf.startswith(b"\\r\\n"):\n                    del self.buf[:2]\n                    self.done = True\n                    return\n                end = self.buf.find(b"\\r\\n\\r\\n")\n                if end == -1:\n                    return\n                raw_tr = bytes(self.buf[:end])\n                del self.buf[: end + 4]\n                self.trailers = parse_trailers(raw_tr)\n                self.done = True\n                return'),
        ],
        "hidden_tests": '''
def test_hidden_byte_by_byte():
    from http_dec.chunked import ChunkedDecoder
    wire = b"a;foo=bar\\r\\n0123456789\\r\\n0;last\\r\\nX-One: 1\\r\\nX-Two: 2\\r\\n\\r\\n"
    dec = ChunkedDecoder()
    for b in wire:
        dec.feed(bytes([b]))
    assert dec.done and bytes(dec.body) == b"0123456789"
    assert dec.trailers == {"x-one": "1", "x-two": "2"}
    dec2 = ChunkedDecoder()
    for b in b"0\\r\\n\\r\\n":
        dec2.feed(bytes([b]))
    assert dec2.done and bytes(dec2.body) == b"" and dec2.trailers == {}
''',
    },

    # 7. Hierarchical INI config with ${section.key} interpolation & cycle detection
    {
        "task_id": "ini_interpolation_config",
        "title": "INI config `${section.key}` interpolation, escaping & cycle detection",
        "problem": "Fix the hierarchical INI resolver (`cfg/parser.py` and `cfg/resolver.py`) so inline `#` comments outside quotes are stripped, `${sec.key}` references resolve recursively across sections, `$$` unescapes to literal `$`, and cyclic references raise `ValueError`.",
        "files": {
            "cfg/__init__.py": "",
            "cfg/parser.py": '''def parse_ini(text: str) -> dict[str, dict[str, str]]:
    data: dict[str, dict[str, str]] = {"DEFAULT": {}}
    section = "DEFAULT"
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            data.setdefault(section, {})
            continue
        if "=" not in line:
            raise ValueError(f"bad line: {line}")
        k, v = line.split("=", 1)
        # BUG 1: doesn't strip inline `#` comment when unquoted!
        data[section][k.strip()] = v.strip()
    return data
''',
            "cfg/resolver.py": '''import re
from cfg.parser import parse_ini

REF_RE = re.compile(r"\\$\\{([^}]+)\\}")

class ConfigResolver:
    def __init__(self, text: str):
        self.raw = parse_ini(text)

    def get(self, section: str, key: str) -> str:
        return self._resolve(section, key, set())

    def _resolve(self, section: str, key: str, stack: set[tuple[str, str]]) -> str:
        if (section, key) in stack:
            raise ValueError(f"cycle detected at {section}.{key}")
        if section in self.raw and key in self.raw[section]:
            val = self.raw[section][key]
        elif key in self.raw["DEFAULT"]:
            val = self.raw["DEFAULT"][key]
        else:
            raise KeyError(f"{section}.{key}")
        # BUG 2: passes same mutable `stack` without removing on exit (false cycle on diamond!)
        # BUG 3: doesn't protect escaped `$$` before REF_RE substitution!
        stack.add((section, key))
        def repl(m):
            ref = m.group(1).strip()
            if "." in ref:
                s, k = ref.split(".", 1)
            else:
                s, k = section, ref
            return self._resolve(s, k, stack)
        return REF_RE.sub(repl, val)
''',
            "tests/test_cfg.py": '''import pytest
from cfg.resolver import ConfigResolver

SAMPLE = """
[base]
host = localhost # local dev
port = 8080

[app]
url1 = http://${base.host}:${base.port}/a
url2 = ${url1}?fallback=${base.host}
price = $$100
"""

def test_diamond_and_comments_and_escape():
    c = ConfigResolver(SAMPLE)
    assert c.get("base", "host") == "localhost"
    assert c.get("app", "url2") == "http://localhost:8080/a?fallback=localhost"
    assert c.get("app", "price") == "$100"

def test_cycle_raises():
    c = ConfigResolver("[a]\\nx = ${y}\\ny = ${x}\\n")
    with pytest.raises(ValueError):
        c.get("a", "x")
''',
        },
        "gold_edits": [
            ("cfg/parser.py", '        # BUG 1: doesn\'t strip inline `#` comment when unquoted!\n        data[section][k.strip()] = v.strip()',
             '        val = v.strip()\n        if val and val[0] in (\'"\', "\'") and val[-1] == val[0] and len(val) >= 2:\n            val = val[1:-1]\n        elif "#" in val:\n            val = val.split("#", 1)[0].strip()\n        data[section][k.strip()] = val'),
            ("cfg/resolver.py", '        # BUG 2: passes same mutable `stack` without removing on exit (false cycle on diamond!)\n        # BUG 3: doesn\'t protect escaped `$$` before REF_RE substitution!\n        stack.add((section, key))\n        def repl(m):\n            ref = m.group(1).strip()\n            if "." in ref:\n                s, k = ref.split(".", 1)\n            else:\n                s, k = section, ref\n            return self._resolve(s, k, stack)\n        return REF_RE.sub(repl, val)',
             '        nxt = stack | {(section, key)}\n        SENTINEL = "\\x00DOLLAR\\x00"\n        work = val.replace("$$", SENTINEL)\n        def repl(m):\n            ref = m.group(1).strip()\n            if "." in ref:\n                s, k = ref.split(".", 1)\n            else:\n                s, k = section, ref\n            return self._resolve(s, k, nxt)\n        return REF_RE.sub(repl, work).replace(SENTINEL, "$")'),
        ],
        "hidden_tests": '''
def test_hidden_cfg_escaped_ref_and_quoted_hash():
    from cfg.resolver import ConfigResolver
    c = ConfigResolver(\'[s]\\na = "color #ff0000"\\nb = $${s.a}\\nc = ${a}|${a}\\n\')
    assert c.get("s", "a") == "color #ff0000"
    assert c.get("s", "b") == "${s.a}"
    assert c.get("s", "c") == "color #ff0000|color #ff0000"
''',
    },

    # 8. Spreadsheet formula engine (ranges, dirty invalidation, #CYCLE!)
    {
        "task_id": "spreadsheet_formula_recalc",
        "title": "Spreadsheet range expansion, dependency invalidation & cycle handling",
        "problem": "Fix the mini spreadsheet engine (`sheet/parser.py` and `sheet/engine.py`) so cell ranges (`A1:B2`) expand across both rows and columns, updating a cell invalidates all transitive cached dependents, and circular formulas evaluate to `'#CYCLE!'` without crashing.",
        "files": {
            "sheet/__init__.py": "",
            "sheet/parser.py": '''import re

CELL_RE = re.compile(r"^([A-Z]+)([0-9]+)$")

def parse_ref(ref: str) -> tuple[int, int]:
    m = CELL_RE.match(ref.strip().upper())
    if not m:
        raise ValueError(f"bad ref: {ref}")
    col_s, row_s = m.groups()
    col = 0
    for ch in col_s:
        col = col * 26 + (ord(ch) - ord("A") + 1)
    return col, int(row_s)

def fmt_ref(col: int, row: int) -> str:
    chars = []
    c = col
    while c > 0:
        c, rem = divmod(c - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars)) + str(row)

def expand_range(spec: str) -> list[str]:
    a, b = spec.split(":", 1)
    c1, r1 = parse_ref(a)
    c2, r2 = parse_ref(b)
    # BUG 1: exclusive upper bound misses last row and last col!
    out = []
    for r in range(min(r1, r2), max(r1, r2)):
        for c in range(min(c1, c2), max(c1, c2)):
            out.append(fmt_ref(c, r))
    return out
''',
            "sheet/engine.py": '''import re
from sheet.parser import expand_range

TOKEN_RE = re.compile(r"[A-Z]+[0-9]+:[A-Z]+[0-9]+|[A-Z]+[0-9]+")

class Sheet:
    def __init__(self):
        self.raw: dict[str, object] = {}
        self.cache: dict[str, object] = {}

    def set_cell(self, ref: str, val: object) -> None:
        ref = ref.upper()
        self.raw[ref] = val
        # BUG 2: only invalidates self, not downstream cached formulas!
        self.cache.pop(ref, None)

    def get(self, ref: str) -> object:
        return self._eval(ref.upper(), set())

    def _eval(self, ref: str, visiting: set[str]) -> object:
        if ref in visiting:
            return "#CYCLE!"
        if ref in self.cache:
            return self.cache[ref]
        v = self.raw.get(ref, 0)
        if not isinstance(v, str) or not v.startswith("="):
            return v
        expr = v[1:].strip().upper()
        nxt = visiting | {ref}
        if expr.startswith("SUM(") and expr.endswith(")"):
            inner = expr[4:-1]
            total = 0.0
            for part in inner.split(","):
                part = part.strip()
                refs = expand_range(part) if ":" in part else [part]
                for r in refs:
                    val = self._eval(r, nxt)
                    if val == "#CYCLE!":
                        return "#CYCLE!"
                    total += float(val)
            res = int(total) if total.is_integer() else total
            self.cache[ref] = res
            return res
        # Simple binary `+` of cell refs or numbers
        total = 0.0
        for tok in expr.split("+"):
            tok = tok.strip()
            if re.fullmatch(r"[A-Z]+[0-9]+", tok):
                val = self._eval(tok, nxt)
                if val == "#CYCLE!":
                    return "#CYCLE!"
                total += float(val)
            else:
                total += float(tok)
        res = int(total) if total.is_integer() else total
        self.cache[ref] = res
        return res
''',
            "tests/test_sheet.py": '''from sheet.engine import Sheet

def test_sum_range_and_invalidation():
    s = Sheet()
    s.set_cell("A1", 10)
    s.set_cell("A2", 20)
    s.set_cell("B1", 3)
    s.set_cell("B2", 7)
    s.set_cell("C1", "=SUM(A1:B2)")
    s.set_cell("D1", "=C1 + 5")
    assert s.get("C1") == 40
    assert s.get("D1") == 45
    s.set_cell("B2", 17)
    assert s.get("D1") == 55

def test_cycle():
    s = Sheet()
    s.set_cell("A1", "=B1 + 1")
    s.set_cell("B1", "=A1 + 1")
    assert s.get("A1") == "#CYCLE!"
''',
        },
        "gold_edits": [
            ("sheet/parser.py", '    # BUG 1: exclusive upper bound misses last row and last col!\n    out = []\n    for r in range(min(r1, r2), max(r1, r2)):\n        for c in range(min(c1, c2), max(c1, c2)):',
             '    out = []\n    for r in range(min(r1, r2), max(r1, r2) + 1):\n        for c in range(min(c1, c2), max(c1, c2) + 1):'),
            ("sheet/engine.py", '        # BUG 2: only invalidates self, not downstream cached formulas!\n        self.cache.pop(ref, None)',
             '        self.cache.clear()'),
        ],
        "hidden_tests": '''
def test_hidden_sheet_single_cell_range_and_break_cycle():
    from sheet.engine import Sheet
    s = Sheet()
    s.set_cell("AA1", 5)
    s.set_cell("AA2", "=SUM(AA1:AA1)")
    assert s.get("AA2") == 5
    s.set_cell("X1", "=X2")
    s.set_cell("X2", "=X1")
    assert s.get("X1") == "#CYCLE!"
    s.set_cell("X2", 12)
    assert s.get("X1") == 12
''',
    },

    # 9. Limit Order Book (price-time FIFO, partial fill, cancel, FOK/IOC)
    {
        "task_id": "orderbook_price_time_fifo",
        "title": "Limit order book price-time priority, partial fills & FOK atomicity",
        "problem": "Fix the limit order book (`ob/book.py` and `ob/types.py`) so buys match asks strictly in lowest-price / earliest-time order, cancels remove resting orders cleanly, and FOK (Fill-Or-Kill) orders never leave partial fills when full liquidity is unavailable.",
        "files": {
            "ob/__init__.py": "",
            "ob/types.py": '''from dataclasses import dataclass

@dataclass
class Order:
    oid: str
    side: str   # "buy" or "sell"
    price: int
    qty: int
    tif: str = "GTC"  # "GTC", "IOC", "FOK"

@dataclass
class Trade:
    buy_id: str
    sell_id: str
    price: int
    qty: int
''',
            "ob/book.py": '''from collections import deque
from ob.types import Order, Trade

class OrderBook:
    def __init__(self):
        self.bids: dict[int, deque[Order]] = {}
        self.asks: dict[int, deque[Order]] = {}
        self.by_id: dict[str, Order] = {}

    def _can_fill_all(self, order: Order) -> bool:
        avail = 0
        if order.side == "buy":
            for p, q in self.asks.items():
                if p <= order.price:
                    avail += sum(o.qty for o in q)
        else:
            for p, q in self.bids.items():
                if p >= order.price:
                    avail += sum(o.qty for o in q)
        return avail >= order.qty

    def submit(self, order: Order) -> list[Trade]:
        # BUG 1: skips FOK liquidity pre-check, causing partial fills!
        trades: list[Trade] = []
        rem = order.qty
        if order.side == "buy":
            # BUG 2: iterates asks in insertion order instead of sorted ascending price!
            for p in list(self.asks.keys()):
                if p > order.price or rem == 0:
                    continue
                q = self.asks[p]
                while q and rem > 0:
                    top = q[0]
                    fill = min(rem, top.qty)
                    trades.append(Trade(order.oid, top.oid, p, fill))
                    rem -= fill
                    top.qty -= fill
                    if top.qty == 0:
                        q.popleft()
                        self.by_id.pop(top.oid, None)
                if not q:
                    del self.asks[p]
        else:
            for p in sorted(self.bids.keys(), reverse=True):
                if p < order.price or rem == 0:
                    break
                q = self.bids[p]
                while q and rem > 0:
                    top = q[0]
                    fill = min(rem, top.qty)
                    trades.append(Trade(top.oid, order.oid, p, fill))
                    rem -= fill
                    top.qty -= fill
                    if top.qty == 0:
                        q.popleft()
                        self.by_id.pop(top.oid, None)
                if not q:
                    del self.bids[p]

        if rem > 0 and order.tif == "GTC":
            resting = Order(order.oid, order.side, order.price, rem, "GTC")
            book = self.bids if order.side == "buy" else self.asks
            book.setdefault(order.price, deque()).append(resting)
            self.by_id[order.oid] = resting
        return trades

    def cancel(self, oid: str) -> bool:
        o = self.by_id.pop(oid, None)
        if o is None:
            return False
        book = self.bids if o.side == "buy" else self.asks
        q = book.get(o.price)
        if q:
            book[o.price] = deque(x for x in q if x.oid != oid)
            if not book[o.price]:
                del book[o.price]
        return True
''',
            "tests/test_book.py": '''from ob.types import Order, Trade
from ob.book import OrderBook

def test_buy_matches_lowest_ask_first():
    b = OrderBook()
    b.submit(Order("s1", "sell", 105, 5))
    b.submit(Order("s2", "sell", 100, 5))
    trades = b.submit(Order("b1", "buy", 110, 6))
    assert trades == [Trade("b1", "s2", 100, 5), Trade("b1", "s1", 105, 1)]

def test_fok_atomic_reject():
    b = OrderBook()
    b.submit(Order("s1", "sell", 100, 4))
    trades = b.submit(Order("b1", "buy", 100, 10, tif="FOK"))
    assert trades == []
    assert b.by_id["s1"].qty == 4
''',
        },
        "gold_edits": [
            ("ob/book.py", '        # BUG 1: skips FOK liquidity pre-check, causing partial fills!\n        trades: list[Trade] = []',
             '        if order.tif == "FOK" and not self._can_fill_all(order):\n            return []\n        trades: list[Trade] = []'),
            ("ob/book.py", '            # BUG 2: iterates asks in insertion order instead of sorted ascending price!\n            for p in list(self.asks.keys()):\n                if p > order.price or rem == 0:\n                    continue',
             '            for p in sorted(self.asks.keys()):\n                if p > order.price or rem == 0:\n                    break'),
        ],
        "hidden_tests": '''
def test_hidden_ioc_and_cancel():
    from ob.types import Order, Trade
    from ob.book import OrderBook
    b = OrderBook()
    b.submit(Order("s1", "sell", 50, 3))
    b.submit(Order("s2", "sell", 50, 4))
    assert b.cancel("s1") is True
    assert b.cancel("s1") is False
    tr = b.submit(Order("b1", "buy", 50, 10, tif="IOC"))
    assert tr == [Trade("b1", "s2", 50, 4)]
    assert "b1" not in b.by_id and not b.bids and not b.asks
''',
    },

    # 10. DNS RFC 1035 wire-format name compression & loop guard
    {
        "task_id": "dns_name_compression_wire",
        "title": "DNS RFC 1035 wire label decompression & pointer cycle guard",
        "problem": "Fix the DNS wire codec (`dns/wire.py` and `dns/packet.py`) so compression pointers (`0xC0`) return the cursor right after the first pointer (not after the jump target), detect pointer loops/out-of-bounds offsets with ValueError, and decode multi-record packets accurately.",
        "files": {
            "dns/__init__.py": "",
            "dns/wire.py": '''def encode_name(name: str) -> bytes:
    out = bytearray()
    for lbl in [p for p in name.strip(".").split(".") if p]:
        b = lbl.encode("ascii")
        if len(b) > 63:
            raise ValueError("label too long")
        out.append(len(b))
        out.extend(b)
    out.append(0)
    return bytes(out)

def decode_name(packet: bytes, offset: int) -> tuple[str, int]:
    labels: list[str] = []
    pos = offset
    jumped = False
    next_offset = offset
    # BUG 1: no visited-offset guard -> infinite loop on malicious pointer cycles!
    while True:
        if pos >= len(packet):
            raise ValueError("offset out of bounds")
        length = packet[pos]
        if length == 0:
            pos += 1
            break
        if (length & 0xC0) == 0xC0:
            if pos + 1 >= len(packet):
                raise ValueError("truncated pointer")
            ptr = ((length & 0x3F) << 8) | packet[pos + 1]
            # BUG 2: overwrites next_offset on every jump instead of only the first!
            next_offset = pos + 2
            pos = ptr
            jumped = True
        else:
            pos += 1
            if pos + length > len(packet):
                raise ValueError("truncated label")
            labels.append(packet[pos : pos + length].decode("ascii"))
            pos += length
    return ".".join(labels), (next_offset if jumped else pos)
''',
            "dns/packet.py": '''import struct
from dns.wire import decode_name

def parse_questions(packet: bytes, qdcount: int, offset: int = 12) -> tuple[list[tuple[str, int, int]], int]:
    qs = []
    pos = offset
    for _ in range(qdcount):
        name, pos = decode_name(packet, pos)
        if pos + 4 > len(packet):
            raise ValueError("truncated question")
        qtype, qclass = struct.unpack_from(">HH", packet, pos)
        pos += 4
        qs.append((name, qtype, qclass))
    return qs, pos
''',
            "tests/test_dns.py": '''import struct, pytest
from dns.wire import encode_name, decode_name
from dns.packet import parse_questions

def test_chained_compression_pointers():
    hdr = b"\\x00" * 12
    # offset 12: example.com
    n1 = encode_name("example.com")  # len 13 (12..24)
    # offset 25: www -> ptr 12
    n2 = b"\\x03www\\xc0\\x0c"  # len 6 (25..30)
    # offset 31: api -> ptr 25
    n3 = b"\\x03api\\xc0\\x19"  # len 6 (31..36)
    pkt = hdr + n1 + struct.pack(">HH", 1, 1) + n2 + struct.pack(">HH", 1, 1) + n3 + struct.pack(">HH", 28, 1)
    # Fix pointers for actual offsets: n1@12 (13b) + 4b = 29; n2@29 (6b) + 4b = 39
    n2 = b"\\x03www\\xc0\\x0c"
    n3 = b"\\x03api\\xc0\\x1d"
    pkt = hdr + n1 + struct.pack(">HH", 1, 1) + n2 + struct.pack(">HH", 1, 1) + n3 + struct.pack(">HH", 28, 1)
    qs, end = parse_questions(pkt, 3, offset=12)
    assert qs == [("example.com", 1, 1), ("www.example.com", 1, 1), ("api.www.example.com", 28, 1)]
    assert end == len(pkt)

def test_pointer_cycle_raises():
    # self-pointing at offset 0: 0xC0 0x00
    with pytest.raises(ValueError):
        decode_name(b"\\xc0\\x00", 0)
''',
        },
        "gold_edits": [
            ("dns/wire.py", '    # BUG 1: no visited-offset guard -> infinite loop on malicious pointer cycles!\n    while True:\n        if pos >= len(packet):\n            raise ValueError("offset out of bounds")\n        length = packet[pos]\n        if length == 0:\n            pos += 1\n            break\n        if (length & 0xC0) == 0xC0:\n            if pos + 1 >= len(packet):\n                raise ValueError("truncated pointer")\n            ptr = ((length & 0x3F) << 8) | packet[pos + 1]\n            # BUG 2: overwrites next_offset on every jump instead of only the first!\n            next_offset = pos + 2\n            pos = ptr\n            jumped = True',
             '    seen: set[int] = set()\n    while True:\n        if pos >= len(packet):\n            raise ValueError("offset out of bounds")\n        if pos in seen:\n            raise ValueError("pointer loop")\n        seen.add(pos)\n        length = packet[pos]\n        if length == 0:\n            pos += 1\n            break\n        if (length & 0xC0) == 0xC0:\n            if pos + 1 >= len(packet):\n                raise ValueError("truncated pointer")\n            ptr = ((length & 0x3F) << 8) | packet[pos + 1]\n            if not jumped:\n                next_offset = pos + 2\n                jumped = True\n            pos = ptr'),
        ],
        "hidden_tests": '''
def test_hidden_dns_two_node_cycle_and_root():
    import pytest
    from dns.wire import decode_name
    assert decode_name(b"\\x00", 0) == ("", 1)
    with pytest.raises(ValueError):
        decode_name(b"\\xc0\\x02\\xc0\\x00", 0)
''',
    },

    # 11. BWT + MTF + RLE reversible block compressor
    {
        "task_id": "rle_bwt_mtf_pipeline",
        "title": "Burrows-Wheeler Transform + Move-To-Front + RLE reversible pipeline",
        "problem": "Fix the reversible compression pipeline (`comp/bwt.py` and `comp/pipeline.py`) so inverse BWT reconstructs the exact original byte sequence via stable LF-mapping, and RLE handles runs longer than 255 bytes cleanly without uint8 overflow.",
        "files": {
            "comp/__init__.py": "",
            "comp/bwt.py": '''def bwt_encode(data: bytes) -> tuple[bytes, int]:
    if not data:
        return b"", 0
    n = len(data)
    doubled = data + data
    order = sorted(range(n), key=lambda i: doubled[i : i + n])
    last = bytes(data[(i - 1) % n] for i in order)
    primary = order.index(0)
    return last, primary

def bwt_decode(last: bytes, primary: int) -> bytes:
    if not last:
        return b""
    n = len(last)
    first = sorted(range(n), key=lambda i: last[i])
    # BUG 1: builds wrong direction of permutation (walks backward instead of forward from primary!)
    out = bytearray()
    idx = primary
    for _ in range(n):
        out.append(last[idx])
        idx = first[idx]
    return bytes(out)
''',
            "comp/pipeline.py": '''from comp.bwt import bwt_encode, bwt_decode

def mtf_encode(data: bytes) -> bytes:
    table = list(range(256))
    out = bytearray()
    for b in data:
        idx = table.index(b)
        out.append(idx)
        table.pop(idx)
        table.insert(0, b)
    return bytes(out)

def mtf_decode(data: bytes) -> bytes:
    table = list(range(256))
    out = bytearray()
    for idx in data:
        b = table[idx]
        out.append(b)
        table.pop(idx)
        table.insert(0, b)
    return bytes(out)

def rle_encode(data: bytes) -> bytes:
    if not data:
        return b""
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        run = 1
        # BUG 2: doesn't cap run at 255 -> ValueError on bytearray.append!
        while i + run < n and data[i + run] == b:
            run += 1
        out.append(run)
        out.append(b)
        i += run
    return bytes(out)

def rle_decode(data: bytes) -> bytes:
    out = bytearray()
    for i in range(0, len(data), 2):
        out.extend([data[i + 1]] * data[i])
    return bytes(out)

def compress_block(data: bytes) -> tuple[int, bytes]:
    bwt, primary = bwt_encode(data)
    return primary, rle_encode(mtf_encode(bwt))

def decompress_block(primary: int, blob: bytes) -> bytes:
    return bwt_decode(mtf_decode(rle_decode(blob)), primary)
''',
            "tests/test_comp.py": '''from comp.bwt import bwt_encode, bwt_decode
from comp.pipeline import compress_block, decompress_block

def test_bwt_banana():
    raw = b"BANANA$"
    last, p = bwt_encode(raw)
    assert bwt_decode(last, p) == raw

def test_pipeline_long_runs():
    raw = b"A" * 600 + b"mississippi" * 10
    p, blob = compress_block(raw)
    assert decompress_block(p, blob) == raw
''',
        },
        "gold_edits": [
            ("comp/bwt.py", '    # BUG 1: builds wrong direction of permutation (walks backward instead of forward from primary!)\n    out = bytearray()\n    idx = primary\n    for _ in range(n):\n        out.append(last[idx])\n        idx = first[idx]',
             '    out = bytearray()\n    idx = first[primary]\n    for _ in range(n):\n        out.append(last[idx])\n        idx = first[idx]'),
            ("comp/pipeline.py", '        # BUG 2: doesn\'t cap run at 255 -> ValueError on bytearray.append!\n        while i + run < n and data[i + run] == b:',
             '        while i + run < n and data[i + run] == b and run < 255:'),
        ],
        "hidden_tests": '''
def test_hidden_comp_binary():
    from comp.pipeline import compress_block, decompress_block
    for raw in [b"", b"x", b"\\x00" * 512 + b"\\xff" * 300, b"the quick brown fox jumps over the lazy dog"]:
        p, blob = compress_block(raw)
        assert decompress_block(p, blob) == raw
''',
    },

    # 12. Compressed Sparse Row (CSR) matrix & Jacobi iterative solver
    {
        "task_id": "matrix_csr_spmv_solver",
        "title": "CSR sparse matrix transpose, SpMV & Jacobi diagonal-dominance solver",
        "problem": "Fix the sparse linear algebra package (`linalg/csr.py` and `linalg/solver.py`) so CSR transpose computes column counts and prefix sums properly, duplicate coordinate entries accumulate when constructing CSR, and Jacobi iteration uses `x_old` consistently across each sweep.",
        "files": {
            "linalg/__init__.py": "",
            "linalg/csr.py": '''class CSRMatrix:
    def __init__(self, nrows: int, ncols: int, indptr: list[int], indices: list[int], data: list[float]):
        self.nrows = nrows
        self.ncols = ncols
        self.indptr = indptr
        self.indices = indices
        self.data = data

    @classmethod
    def from_coo(cls, nrows: int, ncols: int, rows: list[int], cols: list[int], vals: list[float]) -> "CSRMatrix":
        buckets: list[dict[int, float]] = [{} for _ in range(nrows)]
        for r, c, v in zip(rows, cols, vals):
            # BUG 1: overwrites duplicate (r, c) instead of summing!
            buckets[r][c] = v
        indptr = [0]
        indices: list[int] = []
        data: list[float] = []
        for row_map in buckets:
            for c in sorted(row_map):
                indices.append(c)
                data.append(float(row_map[c]))
            indptr.append(len(indices))
        return cls(nrows, ncols, indptr, indices, data)

    def matvec(self, x: list[float]) -> list[float]:
        y = [0.0] * self.nrows
        for r in range(self.nrows):
            s = 0.0
            for k in range(self.indptr[r], self.indptr[r + 1]):
                s += self.data[k] * x[self.indices[k]]
            y[r] = s
        return y

    def transpose(self) -> "CSRMatrix":
        rows, cols, vals = [], [], []
        for r in range(self.nrows):
            for k in range(self.indptr[r], self.indptr[r + 1]):
                rows.append(self.indices[k])
                cols.append(r)
                vals.append(self.data[k])
        return CSRMatrix.from_coo(self.ncols, self.nrows, rows, cols, vals)
''',
            "linalg/solver.py": '''from linalg.csr import CSRMatrix

def jacobi_solve(A: CSRMatrix, b: list[float], tol: float = 1e-9, max_iter: int = 500) -> list[float]:
    n = A.nrows
    x = [0.0] * n
    diag = [0.0] * n
    for r in range(n):
        for k in range(A.indptr[r], A.indptr[r + 1]):
            if A.indices[k] == r:
                diag[r] = A.data[k]
        if abs(diag[r]) < 1e-15:
            raise ValueError(f"zero diagonal at row {r}")

    for _ in range(max_iter):
        max_diff = 0.0
        # BUG 2: mutates x in-place (Gauss-Seidel) AND forgets to subtract diag term properly!
        for r in range(n):
            sigma = 0.0
            for k in range(A.indptr[r], A.indptr[r + 1]):
                c = A.indices[k]
                if c != r:
                    sigma += A.data[k] * x[c]
            new_val = (b[r] - sigma) / diag[r]
            max_diff = max(max_diff, abs(new_val - x[r]))
            x[r] = new_val
        if max_diff < tol:
            break
    return x
''',
            "tests/test_linalg.py": '''import pytest
from linalg.csr import CSRMatrix
from linalg.solver import jacobi_solve

def test_coo_duplicate_accumulation_and_transpose():
    A = CSRMatrix.from_coo(2, 3, [0, 0, 1], [1, 1, 2], [2.0, 3.0, 4.0])
    assert A.matvec([1.0, 2.0, 3.0]) == [10.0, 12.0]
    AT = A.transpose()
    assert AT.matvec([1.0, 2.0]) == [0.0, 5.0, 8.0]

def test_jacobi_exact_first_sweep_and_convergence():
    # Diagonally dominant 2x2: [[4, 1], [1, 3]] x = [1, 2]
    A = CSRMatrix.from_coo(2, 2, [0, 0, 1, 1], [0, 1, 0, 1], [4.0, 1.0, 1.0, 3.0])
    x1 = jacobi_solve(A, [1.0, 2.0], max_iter=1)
    assert x1 == pytest.approx([0.25, 2.0 / 3.0], rel=1e-9)
    xf = jacobi_solve(A, [1.0, 2.0])
    assert A.matvec(xf) == pytest.approx([1.0, 2.0], rel=1e-7)
''',
        },
        "gold_edits": [
            ("linalg/csr.py", '            # BUG 1: overwrites duplicate (r, c) instead of summing!\n            buckets[r][c] = v',
             '            buckets[r][c] = buckets[r].get(c, 0.0) + v'),
            ("linalg/solver.py", '    for _ in range(max_iter):\n        max_diff = 0.0\n        # BUG 2: mutates x in-place (Gauss-Seidel) AND forgets to subtract diag term properly!\n        for r in range(n):\n            sigma = 0.0\n            for k in range(A.indptr[r], A.indptr[r + 1]):\n                c = A.indices[k]\n                if c != r:\n                    sigma += A.data[k] * x[c]\n            new_val = (b[r] - sigma) / diag[r]\n            max_diff = max(max_diff, abs(new_val - x[r]))\n            x[r] = new_val\n        if max_diff < tol:\n            break',
             '    for _ in range(max_iter):\n        x_new = [0.0] * n\n        max_diff = 0.0\n        for r in range(n):\n            sigma = 0.0\n            for k in range(A.indptr[r], A.indptr[r + 1]):\n                c = A.indices[k]\n                if c != r:\n                    sigma += A.data[k] * x[c]\n            x_new[r] = (b[r] - sigma) / diag[r]\n            max_diff = max(max_diff, abs(x_new[r] - x[r]))\n        x = x_new\n        if max_diff < tol:\n            break'),
        ],
        "hidden_tests": '''
def test_hidden_jacobi_3x3():
    import pytest
    from linalg.csr import CSRMatrix
    from linalg.solver import jacobi_solve
    A = CSRMatrix.from_coo(3, 3, [0,0,1,1,1,2,2], [0,1,0,1,2,1,2], [10,-1,-1,10,-1,-1,10])
    b = [9.0, 8.0, 9.0]
    x = jacobi_solve(A, b)
    assert x == pytest.approx([1.0, 1.0, 1.0], rel=1e-7)
''',
    },
]
