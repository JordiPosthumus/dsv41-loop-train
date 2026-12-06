#!/usr/bin/env python3
"""Part 2 (12 more unique, 100% MIT, 0-overlap with Agentic19) Multi-File Python Repo Bugfix Tasks.

Combined with Part 1 = 24 unique multi-file repos (3-4 files each, 2-3 subtle interacting bugs,
public failing repro tests + hidden edge-case grading tests, gold patches verified 0/24 -> 24/24!).
"""
from __future__ import annotations

from typing import Any

TASKS_PART2: list[dict[str, Any]] = [
    # 13. B+ Tree leaf/internal split & range scan
    {
        "task_id": "bptree_page_split",
        "title": "B+ Tree leaf split sibling linkage & inclusive range scan",
        "problem": "Fix the mini B+ Tree (`bptree/node.py` and `bptree/tree.py`) so splitting a full leaf copies (not moves) the separator key up, links `next_leaf` pointers cleanly across multiple splits, and `range_scan(lo, hi)` returns all `(key, value)` pairs with `lo <= key <= hi`.",
        "files": {
            "bptree/__init__.py": "",
            "bptree/node.py": '''class LeafNode:
    def __init__(self):
        self.keys: list[int] = []
        self.vals: list[object] = []
        self.next_leaf: "LeafNode | None" = None

    def insert(self, k: int, v: object) -> None:
        for i, ek in enumerate(self.keys):
            if ek == k:
                self.vals[i] = v
                return
            if k < ek:
                self.keys.insert(i, k)
                self.vals.insert(i, v)
                return
        self.keys.append(k)
        self.vals.append(v)

    def split(self) -> tuple[int, "LeafNode"]:
        mid = len(self.keys) // 2
        right = LeafNode()
        right.keys = self.keys[mid:]
        right.vals = self.vals[mid:]
        self.keys = self.keys[:mid]
        self.vals = self.vals[:mid]
        # BUG 1: forgets to preserve old self.next_leaf on right.next_leaf!
        self.next_leaf = right
        return right.keys[0], right
''',
            "bptree/tree.py": '''from bptree.node import LeafNode

class BPlusTree:
    def __init__(self, max_keys: int = 3):
        self.max_keys = max_keys
        self.head = LeafNode()
        self.leaves: list[LeafNode] = [self.head]

    def _find_leaf(self, key: int) -> LeafNode:
        cur = self.head
        while cur.next_leaf is not None and key >= cur.next_leaf.keys[0]:
            cur = cur.next_leaf
        return cur

    def put(self, key: int, val: object) -> None:
        leaf = self._find_leaf(key)
        leaf.insert(key, val)
        if len(leaf.keys) > self.max_keys:
            _, right = leaf.split()
            self.leaves.append(right)

    def get(self, key: int):
        leaf = self._find_leaf(key)
        for k, v in zip(leaf.keys, leaf.vals):
            if k == key:
                return v
        return None

    def range_scan(self, lo: int, hi: int) -> list[tuple[int, object]]:
        out: list[tuple[int, object]] = []
        cur = self._find_leaf(lo)
        while cur is not None:
            for k, v in zip(cur.keys, cur.vals):
                # BUG 2: uses strict `< hi` instead of inclusive `<= hi`!
                if lo <= k < hi:
                    out.append((k, v))
                elif k > hi:
                    return out
            cur = cur.next_leaf
        return out
''',
            "tests/test_bptree.py": '''from bptree.tree import BPlusTree

def test_multi_split_preserves_chain_and_inclusive_scan():
    t = BPlusTree(max_keys=3)
    for k in [10, 20, 30, 40, 5, 15, 25, 35, 1, 2, 3]:
        t.put(k, f"v{k}")
    assert t.range_scan(1, 40) == [(k, f"v{k}") for k in [1, 2, 3, 5, 10, 15, 20, 25, 30, 35, 40]]
    assert t.get(25) == "v25"
    assert t.get(40) == "v40"
''',
        },
        "gold_edits": [
            ("bptree/node.py", '        # BUG 1: forgets to preserve old self.next_leaf on right.next_leaf!\n        self.next_leaf = right',
             '        right.next_leaf = self.next_leaf\n        self.next_leaf = right'),
            ("bptree/tree.py", '                # BUG 2: uses strict `< hi` instead of inclusive `<= hi`!\n                if lo <= k < hi:',
             '                if lo <= k <= hi:'),
        ],
        "hidden_tests": '''
def test_hidden_bptree_overwrite_and_subrange():
    from bptree.tree import BPlusTree
    t = BPlusTree(max_keys=2)
    for k in range(25, 0, -1):
        t.put(k, k * 10)
    t.put(12, 999)
    assert t.get(12) == 999
    assert t.range_scan(10, 14) == [(10, 100), (11, 110), (12, 999), (13, 130), (14, 140)]
''',
    },

    # 14. Raft log conflict truncation & current-term commit rule
    {
        "task_id": "raft_log_append_commit",
        "title": "Raft AppendEntries conflict truncation & current-term commit rule",
        "problem": "Fix the Raft log replication module (`raft/log.py` and `raft/node.py`) so conflicting suffix entries are truncated only on term mismatch (never truncating an already-matching longer suffix on out-of-order RPCs), and leaders only advance `commit_index` for entries from their own `current_term`.",
        "files": {
            "raft/__init__.py": "",
            "raft/log.py": '''from dataclasses import dataclass

@dataclass
class Entry:
    term: int
    cmd: str

class RaftLog:
    def __init__(self):
        # 1-indexed via dummy at 0
        self.entries: list[Entry] = [Entry(0, "")]

    def last_index(self) -> int:
        return len(self.entries) - 1

    def term_at(self, idx: int) -> int:
        if 0 <= idx < len(self.entries):
            return self.entries[idx].term
        return -1

    def append_entries(self, prev_idx: int, prev_term: int, new_entries: list[Entry]) -> bool:
        if prev_idx > self.last_index() or self.term_at(prev_idx) != prev_term:
            return False
        # BUG 1: unconditionally truncates tail after prev_idx even when entries already match!
        self.entries = self.entries[: prev_idx + 1] + list(new_entries)
        return True
''',
            "raft/node.py": '''from raft.log import Entry, RaftLog

class RaftLeader:
    def __init__(self, current_term: int, log: RaftLog, peers: list[str]):
        self.current_term = current_term
        self.log = log
        self.match_index: dict[str, int] = {p: 0 for p in peers}
        self.commit_index = 0

    def record_match(self, peer: str, idx: int) -> None:
        if idx > self.match_index[peer]:
            self.match_index[peer] = idx

    def advance_commit(self) -> int:
        # Majority including self (1 + len(peers))
        quorum = (len(self.match_index) + 1) // 2 + 1
        for n in range(self.log.last_index(), self.commit_index, -1):
            replicated = 1 + sum(1 for m in self.match_index.values() if m >= n)
            # BUG 2: commits entries from OLD terms directly (violates Raft Figure 8 safety!)
            if replicated >= quorum:
                self.commit_index = n
                break
        return self.commit_index
''',
            "tests/test_raft.py": '''from raft.log import Entry, RaftLog
from raft.node import RaftLeader

def test_stale_append_does_not_truncate_matching_suffix():
    log = RaftLog()
    assert log.append_entries(0, 0, [Entry(1, "a"), Entry(1, "b"), Entry(2, "c")])
    # Out-of-order shorter RPC with matching prefix must NOT erase index 3!
    assert log.append_entries(0, 0, [Entry(1, "a"), Entry(1, "b")])
    assert log.last_index() == 3
    assert log.entries[3] == Entry(2, "c")

def test_leader_only_commits_current_term():
    log = RaftLog()
    log.append_entries(0, 0, [Entry(1, "old1"), Entry(1, "old2")])
    ldr = RaftLeader(current_term=2, log=log, peers=["p1", "p2"])
    ldr.record_match("p1", 2)
    assert ldr.advance_commit() == 0  # term 1 != current_term 2
    log.append_entries(2, 1, [Entry(2, "new3")])
    ldr.record_match("p1", 3)
    assert ldr.advance_commit() == 3
''',
        },
        "gold_edits": [
            ("raft/log.py", '        # BUG 1: unconditionally truncates tail after prev_idx even when entries already match!\n        self.entries = self.entries[: prev_idx + 1] + list(new_entries)',
             '        for offset, ent in enumerate(new_entries):\n            idx = prev_idx + 1 + offset\n            if idx < len(self.entries):\n                if self.entries[idx].term != ent.term:\n                    self.entries = self.entries[:idx]\n                    self.entries.append(ent)\n            else:\n                self.entries.append(ent)'),
            ("raft/node.py", '            # BUG 2: commits entries from OLD terms directly (violates Raft Figure 8 safety!)\n            if replicated >= quorum:',
             '            if replicated >= quorum and self.log.term_at(n) == self.current_term:'),
        ],
        "hidden_tests": '''
def test_hidden_raft_conflict_replaces_tail():
    from raft.log import Entry, RaftLog
    log = RaftLog()
    log.append_entries(0, 0, [Entry(1, "a"), Entry(1, "b"), Entry(1, "stale")])
    assert log.append_entries(1, 1, [Entry(2, "new_b")])
    assert log.last_index() == 2 and log.entries[2] == Entry(2, "new_b")
    assert not log.append_entries(5, 1, [Entry(2, "x")])
''',
    },

    # 15. Counting Bloom Filter with saturating counters & double hashing
    {
        "task_id": "bloom_counting_delete",
        "title": "Counting Bloom filter saturating 4-bit counters & safe delete",
        "problem": "Fix the Counting Bloom Filter (`cbf/hasher.py` and `cbf/filter.py`) so 4-bit counters saturate at 15 instead of wrapping around, saturated counters are never decremented on delete, and deleting a non-member item does not underflow counters below 0.",
        "files": {
            "cbf/__init__.py": "",
            "cbf/hasher.py": '''import hashlib, struct

def double_hashes(item: bytes, k: int, m: int) -> list[int]:
    digest = hashlib.sha256(item).digest()
    h1, h2 = struct.unpack_from(">QQ", digest, 0)
    if h2 % m == 0:
        h2 = 1
    return [(h1 + i * h2) % m for i in range(k)]
''',
            "cbf/filter.py": '''from cbf.hasher import double_hashes

MAX_COUNTER = 15

class CountingBloomFilter:
    def __init__(self, m: int = 128, k: int = 4):
        self.m = m
        self.k = k
        self.counters = [0] * m

    def add(self, item: str) -> None:
        for idx in double_hashes(item.encode("utf-8"), self.k, self.m):
            # BUG 1: wraps modulo 16 instead of saturating at 15!
            self.counters[idx] = (self.counters[idx] + 1) % 16

    def contains(self, item: str) -> bool:
        return all(self.counters[idx] > 0 for idx in double_hashes(item.encode("utf-8"), self.k, self.m))

    def remove(self, item: str) -> bool:
        idxs = double_hashes(item.encode("utf-8"), self.k, self.m)
        if not all(self.counters[idx] > 0 for idx in idxs):
            return False
        for idx in idxs:
            # BUG 2: decrements even when saturated at MAX_COUNTER (15) -> false negatives!
            self.counters[idx] -= 1
        return True
''',
            "tests/test_cbf.py": '''from cbf.filter import CountingBloomFilter, MAX_COUNTER

def test_saturation_prevents_wraparound_and_sticky_delete():
    f = CountingBloomFilter(m=64, k=3)
    for _ in range(20):
        f.add("hot_key")
    assert f.contains("hot_key")
    # Saturated counters stay at 15 even after remove (standard sticky-saturation safety)
    assert f.remove("hot_key") is True
    assert f.contains("hot_key")
    assert max(f.counters) == MAX_COUNTER

def test_normal_add_remove():
    f = CountingBloomFilter(m=256, k=4)
    f.add("alpha")
    f.add("beta")
    assert f.contains("alpha") and f.contains("beta")
    assert f.remove("alpha") is True
    assert not f.contains("alpha")
    assert f.contains("beta")
''',
        },
        "gold_edits": [
            ("cbf/filter.py", '            # BUG 1: wraps modulo 16 instead of saturating at 15!\n            self.counters[idx] = (self.counters[idx] + 1) % 16',
             '            if self.counters[idx] < MAX_COUNTER:\n                self.counters[idx] += 1'),
            ("cbf/filter.py", '            # BUG 2: decrements even when saturated at MAX_COUNTER (15) -> false negatives!\n            self.counters[idx] -= 1',
             '            if 0 < self.counters[idx] < MAX_COUNTER:\n                self.counters[idx] -= 1'),
        ],
        "hidden_tests": '''
def test_hidden_cbf_duplicate_indices_and_missing_remove():
    from cbf.filter import CountingBloomFilter
    f = CountingBloomFilter(m=64, k=4)
    assert f.remove("never_added") is False
    assert min(f.counters) == 0
    f.add("dup")
    f.add("dup")
    f.remove("dup")
    assert f.contains("dup")
    f.remove("dup")
    assert not f.contains("dup")
''',
    },

    # 16. Yen's K-shortest loopless paths
    {
        "task_id": "dijkstra_k_shortest_yen",
        "title": "Yen's K-shortest loopless paths spur-node masking & dedup",
        "problem": "Fix the K-shortest paths engine (`graph/shortest.py` and `graph/yen.py`) so Dijkstra respects blocked nodes/edges cleanly and Yen's algorithm masks shared root-path edges and prior root-path nodes to return strictly loopless K-shortest paths in non-decreasing weight order.",
        "files": {
            "graph/__init__.py": "",
            "graph/shortest.py": '''import heapq

def dijkstra(adj: dict[str, list[tuple[str, int]]], src: str, dst: str,
             blocked_nodes: set[str] | None = None,
             blocked_edges: set[tuple[str, str]] | None = None) -> tuple[int, list[str]] | None:
    bn = blocked_nodes or set()
    be = blocked_edges or set()
    if src in bn or dst in bn:
        return None
    dist = {src: 0}
    prev: dict[str, str] = {}
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d != dist.get(u, 10**18):
            continue
        if u == dst:
            path = [dst]
            while path[-1] != src:
                path.append(prev[path[-1]])
            return d, list(reversed(path))
        for v, w in adj.get(u, []):
            if v in bn or (u, v) in be:
                continue
            nd = d + w
            if nd < dist.get(v, 10**18):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    return None
''',
            "graph/yen.py": '''import heapq
from graph.shortest import dijkstra

def path_cost(adj: dict[str, list[tuple[str, int]]], path: list[str]) -> int:
    total = 0
    for u, v in zip(path, path[1:]):
        w = min(wt for nb, wt in adj[u] if nb == v)
        total += w
    return total

def k_shortest_paths(adj: dict[str, list[tuple[str, int]]], src: str, dst: str, k: int) -> list[tuple[int, list[str]]]:
    first = dijkstra(adj, src, dst)
    if first is None or k <= 0:
        return []
    A: list[tuple[int, list[str]]] = [first]
    B: list[tuple[int, list[str]]] = []
    seen_B: set[tuple[str, ...]] = set()

    for _ in range(1, k):
        _, prev_path = A[-1]
        for i in range(len(prev_path) - 1):
            spur_node = prev_path[i]
            root_path = prev_path[: i + 1]
            blocked_edges: set[tuple[str, str]] = set()
            for _, p in A:
                if len(p) > i and p[: i + 1] == root_path:
                    blocked_edges.add((p[i], p[i + 1]))
            # BUG 1: forgets to block root_path[:-1] nodes -> allows loops back into root!
            blocked_nodes: set[str] = set()
            spur = dijkstra(adj, spur_node, dst, blocked_nodes=blocked_nodes, blocked_edges=blocked_edges)
            if spur is None:
                continue
            _, spur_path = spur
            total_path = root_path[:-1] + spur_path
            tup = tuple(total_path)
            if tup not in seen_B:
                seen_B.add(tup)
                # BUG 2: uses spur[0] instead of full total_path cost!
                heapq.heappush(B, (spur[0], total_path))
        if not B:
            break
        A.append(heapq.heappop(B))
    return A
''',
            "tests/test_yen.py": '''from graph.yen import k_shortest_paths

def test_yen_loopless_costs():
    adj = {
        "C": [("D", 3), ("E", 2)],
        "D": [("C", 3), ("F", 4)],
        "E": [("D", 1), ("F", 2), ("G", 3)],
        "F": [("G", 2), ("H", 1)],
        "G": [("H", 2)],
        "H": [],
    }
    res = k_shortest_paths(adj, "C", "H", 3)
    assert res == [
        (5, ["C", "E", "F", "H"]),
        (7, ["C", "E", "G", "H"]),
        (8, ["C", "D", "F", "H"]),
    ]
    for _, p in res:
        assert len(p) == len(set(p))
''',
        },
        "gold_edits": [
            ("graph/yen.py", '            # BUG 1: forgets to block root_path[:-1] nodes -> allows loops back into root!\n            blocked_nodes: set[str] = set()',
             '            blocked_nodes: set[str] = set(root_path[:-1])'),
            ("graph/yen.py", '                # BUG 2: uses spur[0] instead of full total_path cost!\n                heapq.heappush(B, (spur[0], total_path))',
             '                heapq.heappush(B, (path_cost(adj, total_path), total_path))'),
        ],
        "hidden_tests": '''
def test_hidden_yen_cycle_graph():
    from graph.yen import k_shortest_paths
    adj = {"A": [("B", 1), ("C", 5)], "B": [("A", 1), ("C", 1), ("D", 4)], "C": [("B", 1), ("D", 1)], "D": []}
    res = k_shortest_paths(adj, "A", "D", 4)
    assert [c for c, _ in res] == [3, 5, 6, 10]
    for _, p in res:
        assert len(p) == len(set(p))
''',
    },

    # 17. Thompson NFA Regex Compiler & PikeVM Matcher
    {
        "task_id": "regex_nfa_thompson_vm",
        "title": "Thompson NFA regex compiler & epsilon-closure matcher (`*`, `+`, `?`, `|`, `()`)",
        "problem": "Fix the regex NFA compiler and simulator (`rx/ast.py` and `rx/vm.py`) so implicit concatenation handles `)` followed by `(` or literal, alternation `|` has lower precedence than concatenation, and epsilon closure avoids infinite loops on nullable `*` sub-expressions.",
        "files": {
            "rx/__init__.py": "",
            "rx/ast.py": '''def to_postfix(pattern: str) -> str:
    # Insert explicit concat `.`
    out = []
    for i, ch in enumerate(pattern):
        out.append(ch)
        if i + 1 < len(pattern):
            nxt = pattern[i + 1]
            # BUG 1: forgets to insert concat after `*`, `+`, `?`, `)` when followed by `(` or literal!
            if ch not in ("(", "|") and nxt not in (")", "|", "*", "+", "?"):
                if ch not in ("*", "+", "?", ")"):
                    out.append(".")
    explicit = "".join(out)
    prec = {"|": 1, ".": 2, "*": 3, "+": 3, "?": 3}
    res, ops = [], []
    for ch in explicit:
        if ch == "(":
            ops.append(ch)
        elif ch == ")":
            while ops and ops[-1] != "(":
                res.append(ops.pop())
            ops.pop()
        elif ch in prec:
            while ops and ops[-1] != "(" and prec[ops[-1]] >= prec[ch]:
                res.append(ops.pop())
            ops.append(ch)
        else:
            res.append(ch)
    while ops:
        res.append(ops.pop())
    return "".join(res)
''',
            "rx/vm.py": '''from rx.ast import to_postfix

class State:
    def __init__(self, char: str | None = None, out1=None, out2=None):
        self.char = char  # None = epsilon split/jump, "MATCH" = accept
        self.out1 = out1
        self.out2 = out2

def compile_nfa(pattern: str) -> State:
    if pattern == "":
        return State("MATCH")
    pf = to_postfix(pattern)
    stack: list[tuple[State, list[tuple[State, int]]]] = []

    def patch(dangling, target):
        for st, slot in dangling:
            if slot == 1:
                st.out1 = target
            else:
                st.out2 = target

    for ch in pf:
        if ch == ".":
            s2, d2 = stack.pop()
            s1, d1 = stack.pop()
            patch(d1, s2)
            stack.append((s1, d2))
        elif ch == "|":
            s2, d2 = stack.pop()
            s1, d1 = stack.pop()
            st = State(None, s1, s2)
            stack.append((st, d1 + d2))
        elif ch == "*":
            s1, d1 = stack.pop()
            st = State(None, s1, None)
            patch(d1, st)
            stack.append((st, [(st, 2)]))
        elif ch == "+":
            s1, d1 = stack.pop()
            st = State(None, s1, None)
            patch(d1, st)
            stack.append((s1, [(st, 2)]))
        elif ch == "?":
            s1, d1 = stack.pop()
            st = State(None, s1, None)
            stack.append((st, d1 + [(st, 2)]))
        else:
            st = State(ch)
            stack.append((st, [(st, 1)]))

    start, dangling = stack.pop()
    patch(dangling, State("MATCH"))
    return start

def _add_state(states: set[State], st: State | None) -> None:
    if st is None:
        return
    # BUG 2: doesn't check `st in states` BEFORE recursing on epsilon edges -> RecursionError on `(a*)*`!
    if st.char is None:
        _add_state(states, st.out1)
        _add_state(states, st.out2)
    else:
        states.add(st)

def fullmatch(pattern: str, text: str) -> bool:
    start = compile_nfa(pattern)
    cur: set[State] = set()
    _add_state(cur, start)
    for ch in text:
        nxt: set[State] = set()
        for st in cur:
            if st.char == ch:
                _add_state(nxt, st.out1)
        cur = nxt
    return any(st.char == "MATCH" for st in cur)
''',
            "tests/test_rx.py": '''from rx.vm import fullmatch

def test_concat_after_quantifiers_and_groups():
    assert fullmatch("(ab)+c", "ababc")
    assert not fullmatch("(ab)+c", "c")
    assert fullmatch("a*b?c", "bc")
    assert fullmatch("(a|b)(c|d)", "bd")

def test_nested_nullable_star():
    assert fullmatch("(a*)*b", "aaab")
    assert fullmatch("(a*)*b", "b")
    assert not fullmatch("(a*)*b", "aaa")
''',
        },
        "gold_edits": [
            ("rx/ast.py", '            # BUG 1: forgets to insert concat after `*`, `+`, `?`, `)` when followed by `(` or literal!\n            if ch not in ("(", "|") and nxt not in (")", "|", "*", "+", "?"):\n                if ch not in ("*", "+", "?", ")"):\n                    out.append(".")',
             '            if ch not in ("(", "|") and nxt not in (")", "|", "*", "+", "?"):\n                out.append(".")'),
            ("rx/vm.py", 'def _add_state(states: set[State], st: State | None) -> None:\n    if st is None:\n        return\n    # BUG 2: doesn\'t check `st in states` BEFORE recursing on epsilon edges -> RecursionError on `(a*)*`!\n    if st.char is None:\n        _add_state(states, st.out1)\n        _add_state(states, st.out2)\n    else:\n        states.add(st)',
             'def _add_state(states: set[State], st: State | None, visited: set[State] | None = None) -> None:\n    if visited is None:\n        visited = set()\n    if st is None or st in visited:\n        return\n    visited.add(st)\n    if st.char is None:\n        _add_state(states, st.out1, visited)\n        _add_state(states, st.out2, visited)\n    else:\n        states.add(st)'),
        ],
        "hidden_tests": '''
def test_hidden_rx_complex():
    from rx.vm import fullmatch
    assert fullmatch("((a|b)*c)+", "abcaac")
    assert not fullmatch("((a|b)*c)+", "abcaa")
    assert fullmatch("x(y?)*z", "xz")
''',
    },

    # 18. 2D Quadtree spatial index
    {
        "task_id": "quadtree_spatial_index",
        "title": "2D Quadtree subdivision boundary & AABB range query",
        "problem": "Fix the 2D Quadtree (`geo/bounds.py` and `geo/quadtree.py`) so AABB intersection handles touching/overlapping boxes cleanly, subdividing re-distributes existing points into the 4 child quadrants, and boundary-straddling points are never lost.",
        "files": {
            "geo/__init__.py": "",
            "geo/bounds.py": '''from dataclasses import dataclass

@dataclass(frozen=True)
class Rect:
    x0: float
    y0: float
    x1: float
    y1: float

    def contains(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1

    def intersects(self, other: "Rect") -> bool:
        # BUG 1: inverted/wrong separation check misses partial overlaps!
        return self.x0 <= other.x0 <= self.x1 and self.y0 <= other.y0 <= self.y1
''',
            "geo/quadtree.py": '''from geo.bounds import Rect

class QuadTree:
    def __init__(self, boundary: Rect, capacity: int = 4, max_depth: int = 12, depth: int = 0):
        self.boundary = boundary
        self.capacity = capacity
        self.max_depth = max_depth
        self.depth = depth
        self.points: list[tuple[float, float, object]] = []
        self.children: list["QuadTree"] | None = None

    def _subdivide(self) -> None:
        b = self.boundary
        mx = (b.x0 + b.x1) / 2.0
        my = (b.y0 + b.y1) / 2.0
        self.children = [
            QuadTree(Rect(b.x0, b.y0, mx, my), self.capacity, self.max_depth, self.depth + 1),
            QuadTree(Rect(mx, b.y0, b.x1, my), self.capacity, self.max_depth, self.depth + 1),
            QuadTree(Rect(b.x0, my, mx, b.y1), self.capacity, self.max_depth, self.depth + 1),
            QuadTree(Rect(mx, my, b.x1, b.y1), self.capacity, self.max_depth, self.depth + 1),
        ]
        # BUG 2: forgets to re-insert existing self.points into children and clear self.points!

    def insert(self, x: float, y: float, payload: object = None) -> bool:
        if not self.boundary.contains(x, y):
            return False
        if self.children is None:
            if len(self.points) < self.capacity or self.depth >= self.max_depth:
                self.points.append((x, y, payload))
                return True
            self._subdivide()
        for ch in self.children:
            if ch.insert(x, y, payload):
                return True
        return False

    def query(self, box: Rect) -> list[tuple[float, float, object]]:
        out: list[tuple[float, float, object]] = []
        if not self.boundary.intersects(box):
            return out
        for p in self.points:
            if box.contains(p[0], p[1]):
                out.append(p)
        if self.children is not None:
            for ch in self.children:
                out.extend(ch.query(box))
        return out
''',
            "tests/test_geo.py": '''from geo.bounds import Rect
from geo.quadtree import QuadTree

def test_quadtree_query_and_subdivide():
    qt = QuadTree(Rect(0, 0, 100, 100), capacity=2)
    pts = [(10, 10, "a"), (90, 10, "b"), (10, 90, "c"), (90, 90, "d"), (50, 50, "mid")]
    for x, y, lbl in pts:
        assert qt.insert(x, y, lbl)
    # Query box whose x0 < boundary.x0 still overlaps!
    hits = qt.query(Rect(-10, -10, 55, 55))
    assert sorted(h[2] for h in hits) == ["a", "mid"]
    assert qt.points == []  # parent redistributed its points on subdivide
''',
        },
        "gold_edits": [
            ("geo/bounds.py", '        # BUG 1: inverted/wrong separation check misses partial overlaps!\n        return self.x0 <= other.x0 <= self.x1 and self.y0 <= other.y0 <= self.y1',
             '        return not (other.x1 < self.x0 or other.x0 > self.x1 or other.y1 < self.y0 or other.y0 > self.y1)'),
            ("geo/quadtree.py", '        # BUG 2: forgets to re-insert existing self.points into children and clear self.points!',
             '        old = self.points\n        self.points = []\n        for x, y, payload in old:\n            for ch in self.children:\n                if ch.insert(x, y, payload):\n                    break'),
        ],
        "hidden_tests": '''
def test_hidden_quadtree_exact_bruteforce_parity():
    import random
    from geo.bounds import Rect
    from geo.quadtree import QuadTree
    rng = random.Random(7)
    qt = QuadTree(Rect(0, 0, 100, 100), capacity=3)
    pts = [(rng.uniform(0, 100), rng.uniform(0, 100), i) for i in range(60)]
    for x, y, i in pts:
        assert qt.insert(x, y, i)
    q = Rect(20, 30, 75, 80)
    got = sorted(p[2] for p in qt.query(q))
    exp = sorted(i for x, y, i in pts if q.contains(x, y))
    assert got == exp
''',
    },

    # 19. Mini Template Engine ({% if/else %}, {% for %}, scope shadowing & filters)
    {
        "task_id": "template_jinja_mini_eval",
        "title": "Mini template engine `{% for %}` scope restoration & filter pipes",
        "problem": "Fix the mini template engine (`tpl/parser.py` and `tpl/render.py`) so filter chains (`{{ name | strip | upper }}`) apply left-to-right, `{% for %}` loops restore outer shadowed variables cleanly on exit, and `{% if ... %}...{% else %}...{% endif %}` handles falsy empty collections accurately.",
        "files": {
            "tpl/__init__.py": "",
            "tpl/parser.py": '''import re

TOK_RE = re.compile(r"(\\{\\{.*?\\}\\}|\\{%.*?%\\})", re.DOTALL)

def tokenize(src: str) -> list[tuple[str, str]]:
    out = []
    for part in TOK_RE.split(src):
        if not part:
            continue
        if part.startswith("{{") and part.endswith("}}"):
            out.append(("EXPR", part[2:-2].strip()))
        elif part.startswith("{%") and part.endswith("%}"):
            out.append(("TAG", part[2:-2].strip()))
        else:
            out.append(("TEXT", part))
    return out
''',
            "tpl/render.py": '''from tpl.parser import tokenize

FILTERS = {
    "upper": lambda s: str(s).upper(),
    "lower": lambda s: str(s).lower(),
    "strip": lambda s: str(s).strip(),
    "len": lambda x: len(x),
}

def _eval_expr(expr: str, ctx: dict) -> object:
    parts = [p.strip() for p in expr.split("|")]
    val = ctx.get(parts[0], "")
    # BUG 1: applies filters in reverse order!
    for f in reversed(parts[1:]):
        val = FILTERS[f](val)
    return val

def render(src: str, context: dict) -> str:
    tokens = tokenize(src)
    ctx = dict(context)
    out, _ = _render_block(tokens, 0, ctx, stop_tags=set())
    return "".join(out)

def _render_block(tokens, i: int, ctx: dict, stop_tags: set[str]):
    out: list[str] = []
    n = len(tokens)
    while i < n:
        kind, val = tokens[i]
        if kind == "TEXT":
            out.append(val)
            i += 1
        elif kind == "EXPR":
            out.append(str(_eval_expr(val, ctx)))
            i += 1
        elif kind == "TAG":
            if val in stop_tags:
                return out, i
            if val.startswith("for "):
                # format: for x in items
                _, var, _, seq_name = val.split()
                seq = ctx.get(seq_name, [])
                body_start = i + 1
                # Find matching endfor
                _, end_i = _render_block(tokens, body_start, dict(ctx), stop_tags={"endfor"})
                # BUG 2: leaks loop variable `var` into outer `ctx` instead of restoring shadowed value!
                for item in seq:
                    ctx[var] = item
                    chunk, _ = _render_block(tokens, body_start, ctx, stop_tags={"endfor"})
                    out.extend(chunk)
                i = end_i + 1
            elif val.startswith("if "):
                cond_name = val[3:].strip()
                cond = bool(ctx.get(cond_name))
                t_out, mid = _render_block(tokens, i + 1, ctx, stop_tags={"else", "endif"})
                if mid < n and tokens[mid][1] == "else":
                    f_out, end_i = _render_block(tokens, mid + 1, ctx, stop_tags={"endif"})
                else:
                    f_out, end_i = [], mid
                out.extend(t_out if cond else f_out)
                i = end_i + 1
            else:
                raise ValueError(f"unexpected tag: {val}")
    return out, i
''',
            "tests/test_tpl.py": '''from tpl.render import render

def test_filters_and_for_scope():
    src = "{% for x in items %}{{ x | strip | upper }},{% endfor %}{{ x }}"
    res = render(src, {"items": [" a ", " b "], "x": "outer"})
    assert res == "A,B,outer"

def test_if_else_and_len_filter():
    src = "{% if ok %}{{ items | len }}{% else %}none{% endif %}"
    assert render(src, {"ok": True, "items": [1, 2, 3]}) == "3"
    assert render(src, {"ok": False, "items": [1, 2, 3]}) == "none"
''',
        },
        "gold_edits": [
            ("tpl/render.py", '    # BUG 1: applies filters in reverse order!\n    for f in reversed(parts[1:]):',
             '    for f in parts[1:]:'),
            ("tpl/render.py", '                # BUG 2: leaks loop variable `var` into outer `ctx` instead of restoring shadowed value!\n                for item in seq:\n                    ctx[var] = item\n                    chunk, _ = _render_block(tokens, body_start, ctx, stop_tags={"endfor"})\n                    out.extend(chunk)',
             '                had_prev = var in ctx\n                prev_val = ctx.get(var)\n                try:\n                    for item in seq:\n                        ctx[var] = item\n                        chunk, _ = _render_block(tokens, body_start, ctx, stop_tags={"endfor"})\n                        out.extend(chunk)\n                finally:\n                    if had_prev:\n                        ctx[var] = prev_val\n                    else:\n                        ctx.pop(var, None)'),
        ],
        "hidden_tests": '''
def test_hidden_tpl_filter_order_matters():
    from tpl.render import render
    # strip then len != len then strip (len returns int -> strip turns to str)
    assert render("{{ s | strip | len }}", {"s": "  hi  "}) == "2"
    assert render("{% for k in ks %}{{ k }}{% endfor %}[{{ k }}]", {"ks": ["1", "2"]}) == "12[]"
''',
    },

    # 20. Path wildcard glob matcher (*, **, ?, [a-z], [!a-z])
    {
        "task_id": "trie_wildcard_glob_fs",
        "title": "Path glob matcher (`*`, `**`, `?`, `[!a-z]`) across directory boundaries",
        "problem": "Fix the path glob engine (`globx/tokens.py` and `globx/matcher.py`) so single `*` never crosses `/` directory boundaries, `**` matches zero or more path segments cleanly, and negated character classes `[!0-9]` exclude the listed range.",
        "files": {
            "globx/__init__.py": "",
            "globx/tokens.py": '''def match_segment(pat: str, seg: str) -> bool:
    """Match a single path segment (no `/`) supporting `*`, `?`, `[abc]`, `[a-z]`, `[!a-z]`."""
    memo: dict[tuple[int, int], bool] = {}

    def match_class(cls_body: str, ch: str) -> bool:
        neg = False
        body = cls_body
        if body.startswith("!") or body.startswith("^"):
            neg = True
            body = body[1:]
        hit = False
        j = 0
        while j < len(body):
            if j + 2 < len(body) and body[j + 1] == "-":
                if body[j] <= ch <= body[j + 2]:
                    hit = True
                j += 3
            else:
                if ch == body[j]:
                    hit = True
                j += 1
        # BUG 1: forgets to invert `hit` when `neg` is True!
        return hit

    def dp(i: int, j: int) -> bool:
        if (i, j) in memo:
            return memo[(i, j)]
        if i == len(pat):
            return j == len(seg)
        if pat[i] == "*":
            res = dp(i + 1, j) or (j < len(seg) and dp(i, j + 1))
        elif pat[i] == "?":
            res = j < len(seg) and dp(i + 1, j + 1)
        elif pat[i] == "[":
            end = pat.find("]", i + 1)
            if end == -1:
                res = j < len(seg) and seg[j] == "[" and dp(i + 1, j + 1)
            else:
                res = j < len(seg) and match_class(pat[i + 1 : end], seg[j]) and dp(end + 1, j + 1)
        else:
            res = j < len(seg) and pat[i] == seg[j] and dp(i + 1, j + 1)
        memo[(i, j)] = res
        return res

    return dp(0, 0)
''',
            "globx/matcher.py": '''from globx.tokens import match_segment

def match_path(pattern: str, path: str) -> bool:
    p_segs = [s for s in pattern.strip("/").split("/") if s]
    t_segs = [s for s in path.strip("/").split("/") if s]
    memo: dict[tuple[int, int], bool] = {}

    def dp(i: int, j: int) -> bool:
        if (i, j) in memo:
            return memo[(i, j)]
        if i == len(p_segs):
            return j == len(t_segs)
        if p_segs[i] == "**":
            # BUG 2: requires `**` to consume at least 1 segment instead of 0 or more!
            res = j < len(t_segs) and (dp(i + 1, j + 1) or dp(i, j + 1))
        else:
            res = j < len(t_segs) and match_segment(p_segs[i], t_segs[j]) and dp(i + 1, j + 1)
        memo[(i, j)] = res
        return res

    return dp(0, 0)
''',
            "tests/test_globx.py": '''from globx.matcher import match_path

def test_globstar_zero_segments_and_star_boundary():
    assert match_path("src/**/*.py", "src/main.py")
    assert match_path("src/**/*.py", "src/a/b/main.py")
    assert not match_path("src/*.py", "src/a/main.py")

def test_negated_char_class():
    assert match_path("log_[!0-9].txt", "log_a.txt")
    assert not match_path("log_[!0-9].txt", "log_5.txt")
''',
        },
        "gold_edits": [
            ("globx/tokens.py", '        # BUG 1: forgets to invert `hit` when `neg` is True!\n        return hit',
             '        return (not hit) if neg else hit'),
            ("globx/matcher.py", '            # BUG 2: requires `**` to consume at least 1 segment instead of 0 or more!\n            res = j < len(t_segs) and (dp(i + 1, j + 1) or dp(i, j + 1))',
             '            res = dp(i + 1, j) or (j < len(t_segs) and dp(i, j + 1))'),
        ],
        "hidden_tests": '''
def test_hidden_globx_trailing_globstar():
    from globx.matcher import match_path
    assert match_path("a/**", "a")
    assert match_path("a/**", "a/b/c")
    assert match_path("f?[a-c][!x-z].py", "f1b0.py")
    assert not match_path("f?[a-c][!x-z].py", "f1by.py")
''',
    },

    # 21. Priority deadline scheduler with starvation aging
    {
        "task_id": "priority_work_steal_sched",
        "title": "Priority scheduler aging & deterministic tie-breaking",
        "problem": "Fix the priority task scheduler (`sched/queue.py` and `sched/runner.py`) so effective priority increases linearly with wait time (`base_prio + age_ticks * aging_rate`), ties break by earliest arrival sequence (FIFO), and cancelling a queued task removes it cleanly.",
        "files": {
            "sched/__init__.py": "",
            "sched/queue.py": '''from dataclasses import dataclass

@dataclass
class Task:
    tid: str
    base_prio: int
    submit_tick: int
    seq: int
    duration: int = 1
    cancelled: bool = False

class AgingQueue:
    def __init__(self, aging_rate: float = 0.5):
        self.aging_rate = aging_rate
        self.tasks: list[Task] = []
        self._seq = 0

    def push(self, tid: str, base_prio: int, now: int, duration: int = 1) -> Task:
        t = Task(tid, base_prio, now, self._seq, duration)
        self._seq += 1
        self.tasks.append(t)
        return t

    def cancel(self, tid: str) -> bool:
        for t in self.tasks:
            if t.tid == tid and not t.cancelled:
                t.cancelled = True
                return True
        return False

    def pop_best(self, now: int) -> Task | None:
        live = [t for t in self.tasks if not t.cancelled]
        if not live:
            return None
        # BUG 1: ignores aging_rate and breaks ties by descending seq (LIFO) instead of FIFO!
        best = max(live, key=lambda t: (t.base_prio, t.seq))
        self.tasks.remove(best)
        return best
''',
            "sched/runner.py": '''from sched.queue import AgingQueue

def run_schedule(events: list[tuple[int, str, int, int]], aging_rate: float = 0.5) -> list[tuple[int, str]]:
    """events: (submit_tick, tid, base_prio, duration). Returns [(start_tick, tid), ...]."""
    ev = sorted(events, key=lambda e: (e[0], e[1]))
    q = AgingQueue(aging_rate=aging_rate)
    out: list[tuple[int, str]] = []
    idx = 0
    now = 0
    while idx < len(ev) or any(not t.cancelled for t in q.tasks):
        while idx < len(ev) and ev[idx][0] <= now:
            st, tid, pr, dur = ev[idx]
            q.push(tid, pr, st, dur)
            idx += 1
        nxt = q.pop_best(now)
        if nxt is None:
            now = ev[idx][0]
            continue
        out.append((now, nxt.tid))
        # BUG 2: advances `now` by 1 instead of `nxt.duration`!
        now += 1
    return out
''',
            "tests/test_sched.py": '''from sched.queue import AgingQueue
from sched.runner import run_schedule

def test_aging_prevents_starvation_and_fifo_ties():
    q = AgingQueue(aging_rate=1.0)
    q.push("low_old", base_prio=1, now=0)
    q.push("high_new", base_prio=5, now=5)
    # At tick 5: low_old effective = 1 + 5*1.0 = 6 > 5!
    assert q.pop_best(now=5).tid == "low_old"

    q2 = AgingQueue(aging_rate=0.0)
    q2.push("first", base_prio=3, now=0)
    q2.push("second", base_prio=3, now=0)
    assert q2.pop_best(now=0).tid == "first"

def test_runner_respects_duration():
    res = run_schedule([(0, "a", 10, 3), (1, "b", 5, 2)], aging_rate=0.0)
    assert res == [(0, "a"), (3, "b")]
''',
        },
        "gold_edits": [
            ("sched/queue.py", '        # BUG 1: ignores aging_rate and breaks ties by descending seq (LIFO) instead of FIFO!\n        best = max(live, key=lambda t: (t.base_prio, t.seq))',
             '        best = max(live, key=lambda t: (t.base_prio + max(0, now - t.submit_tick) * self.aging_rate, -t.seq))'),
            ("sched/runner.py", '        # BUG 2: advances `now` by 1 instead of `nxt.duration`!\n        now += 1',
             '        now += nxt.duration'),
        ],
        "hidden_tests": '''
def test_hidden_sched_cancel_and_idle_jump():
    from sched.queue import AgingQueue
    from sched.runner import run_schedule
    q = AgingQueue(aging_rate=0.5)
    q.push("x", 10, 0)
    assert q.cancel("x") is True and q.pop_best(0) is None
    assert run_schedule([(5, "late", 1, 4), (6, "next", 2, 1)], aging_rate=0.0) == [(5, "late"), (9, "next")]
''',
    },

    # 22. Recurring calendar RRULE expander
    {
        "task_id": "calendar_rrule_expander",
        "title": "Recurring calendar RRULE (`WEEKLY`, `INTERVAL`, `BYDAY`, `EXDATE`)",
        "problem": "Fix the calendar recurrence expander (`cal/dates.py` and `cal/rrule.py`) so `WEEKLY` rules with `INTERVAL > 1` and multiple `BYDAY` weekdays advance weeks correctly without skipping weekdays in the start week, and `EXDATE` exclusions do not consume the `COUNT` quota.",
        "files": {
            "cal/__init__.py": "",
            "cal/dates.py": '''from datetime import date, timedelta

DAY_MAP = {"MO": 0, "TU": 1, "WE": 2, "TH": 3, "FR": 4, "SA": 5, "SU": 6}

def week_start_monday(d: date) -> date:
    return d - timedelta(days=d.weekday())
''',
            "cal/rrule.py": '''from datetime import date, timedelta
from cal.dates import DAY_MAP, week_start_monday

def expand_weekly(
    dtstart: date,
    byday: list[str],
    interval: int = 1,
    count: int | None = None,
    until: date | None = None,
    exdates: set[date] | None = None,
) -> list[date]:
    ex = exdates or set()
    target_wds = sorted({DAY_MAP[d.upper()] for d in byday})
    out: list[date] = []
    # BUG 1: starts from dtstart + 7*interval after first match instead of stepping week-by-week!
    # BUG 2: counts excluded `exdates` against `count`!
    emitted_or_skipped = 0
    week_mon = week_start_monday(dtstart)
    while True:
        for wd in target_wds:
            cand = week_mon + timedelta(days=wd)
            if cand < dtstart:
                continue
            if until is not None and cand > until:
                return out
            emitted_or_skipped += 1
            if cand not in ex:
                out.append(cand)
            if count is not None and emitted_or_skipped >= count:
                return out
        week_mon += timedelta(days=7)  # BUG: ignores `interval`!
''',
            "tests/test_cal.py": '''from datetime import date
from cal.rrule import expand_weekly

def test_biweekly_byday_and_exdate():
    # 2026-01-07 is Wednesday
    res = expand_weekly(
        date(2026, 1, 7),
        byday=["MO", "WE", "FR"],
        interval=2,
        count=4,
        exdates={date(2026, 1, 9)},  # skip Friday Jan 9 -> should NOT eat count!
    )
    assert res == [
        date(2026, 1, 7),   # Wed wk 0
        date(2026, 1, 19),  # Mon wk 2
        date(2026, 1, 21),  # Wed wk 2
        date(2026, 1, 23),  # Fri wk 2
    ]
''',
        },
        "gold_edits": [
            ("cal/rrule.py", '    # BUG 1: starts from dtstart + 7*interval after first match instead of stepping week-by-week!\n    # BUG 2: counts excluded `exdates` against `count`!\n    emitted_or_skipped = 0\n    week_mon = week_start_monday(dtstart)\n    while True:\n        for wd in target_wds:\n            cand = week_mon + timedelta(days=wd)\n            if cand < dtstart:\n                continue\n            if until is not None and cand > until:\n                return out\n            emitted_or_skipped += 1\n            if cand not in ex:\n                out.append(cand)\n            if count is not None and emitted_or_skipped >= count:\n                return out\n        week_mon += timedelta(days=7)  # BUG: ignores `interval`!',
             '    week_mon = week_start_monday(dtstart)\n    while True:\n        for wd in target_wds:\n            cand = week_mon + timedelta(days=wd)\n            if cand < dtstart:\n                continue\n            if until is not None and cand > until:\n                return out\n            if cand not in ex:\n                out.append(cand)\n                if count is not None and len(out) >= count:\n                    return out\n        week_mon += timedelta(days=7 * interval)'),
        ],
        "hidden_tests": '''
def test_hidden_cal_until_and_leap_year():
    from datetime import date
    from cal.rrule import expand_weekly
    # 2024 is leap year; Feb 29 2024 is Thursday
    res = expand_weekly(date(2024, 2, 22), byday=["TH"], interval=1, until=date(2024, 3, 7))
    assert res == [date(2024, 2, 22), date(2024, 2, 29), date(2024, 3, 7)]
''',
    },

    # 23. Rope string editor (split, concat, insert, delete, line index)
    {
        "task_id": "rope_string_editor",
        "title": "Rope text buffer split, delete range & line-offset indexing",
        "problem": "Fix the Rope text buffer (`rope/node.py` and `rope/buffer.py`) so `split(pos)` handles `pos == 0`, `pos == total_len`, and exact interior boundaries cleanly, `delete(start, end)` preserves accurate subtree weights, and `line_at(offset)` computes 0-based `(line, col)` properly.",
        "files": {
            "rope/__init__.py": "",
            "rope/node.py": '''class RopeNode:
    def __init__(self, text: str | None = None, left: "RopeNode | None" = None, right: "RopeNode | None" = None):
        self.text = text
        self.left = left
        self.right = right
        if text is not None:
            self.weight = len(text)
            self.length = len(text)
        else:
            self.weight = left.length if left else 0
            self.length = self.weight + (right.length if right else 0)

def concat(a: RopeNode | None, b: RopeNode | None) -> RopeNode | None:
    if a is None or a.length == 0:
        return b
    if b is None or b.length == 0:
        return a
    return RopeNode(left=a, right=b)

def split(node: RopeNode | None, idx: int) -> tuple[RopeNode | None, RopeNode | None]:
    if node is None or idx <= 0:
        return None, node
    if idx >= node.length:
        return node, None
    if node.text is not None:
        return RopeNode(node.text[:idx]), RopeNode(node.text[idx:])
    if idx < node.weight:
        ll, lr = split(node.left, idx)
        return ll, concat(lr, node.right)
    # BUG 1: passes `idx` instead of `idx - node.weight` when descending right!
    rl, rr = split(node.right, idx)
    return concat(node.left, rl), rr

def to_str(node: RopeNode | None) -> str:
    if node is None:
        return ""
    if node.text is not None:
        return node.text
    return to_str(node.left) + to_str(node.right)
''',
            "rope/buffer.py": '''from rope.node import RopeNode, concat, split, to_str

class RopeBuffer:
    def __init__(self, initial: str = ""):
        self.root = RopeNode(initial) if initial else None

    def text(self) -> str:
        return to_str(self.root)

    def insert(self, idx: int, s: str) -> None:
        left, right = split(self.root, idx)
        self.root = concat(concat(left, RopeNode(s)), right)

    def delete(self, start: int, end: int) -> None:
        left, rest = split(self.root, start)
        # BUG 2: splits `rest` at `end` instead of `end - start`!
        _, right = split(rest, end)
        self.root = concat(left, right)

    def line_col(self, offset: int) -> tuple[int, int]:
        s = self.text()
        if offset < 0 or offset > len(s):
            raise IndexError(offset)
        prefix = s[:offset]
        line = prefix.count("\\n")
        last_nl = prefix.rfind("\\n")
        col = offset if last_nl == -1 else offset - last_nl - 1
        return line, col
''',
            "tests/test_rope.py": '''from rope.buffer import RopeBuffer

def test_insert_delete_right_subtree():
    b = RopeBuffer("Hello")
    b.insert(5, ", ")
    b.insert(7, "world!")
    assert b.text() == "Hello, world!"
    b.delete(5, 7)
    assert b.text() == "Helloworld!"
    b.insert(5, " ")
    assert b.text() == "Hello world!"

def test_line_col():
    b = RopeBuffer("ab\\ncde\\nf")
    assert b.line_col(0) == (0, 0)
    assert b.line_col(3) == (1, 0)
    assert b.line_col(5) == (1, 2)
''',
        },
        "gold_edits": [
            ("rope/node.py", '    # BUG 1: passes `idx` instead of `idx - node.weight` when descending right!\n    rl, rr = split(node.right, idx)',
             '    rl, rr = split(node.right, idx - node.weight)'),
            ("rope/buffer.py", '        # BUG 2: splits `rest` at `end` instead of `end - start`!\n        _, right = split(rest, end)',
             '        _, right = split(rest, max(0, end - start))'),
        ],
        "hidden_tests": '''
def test_hidden_rope_many_edits():
    from rope.buffer import RopeBuffer
    b = RopeBuffer("0123456789")
    b.insert(3, "ABC")
    b.insert(10, "XYZ")
    b.delete(2, 6)
    assert b.text() == "013456XYZ789"
''',
    },

    # 24. Bounded Actor Mailbox with Backpressure & Dead-Letter Routing
    {
        "task_id": "actor_mailbox_backpressure",
        "title": "Actor mailbox bounded backpressure, dead-letter & FIFO drain",
        "problem": "Fix the deterministic actor runtime (`actor/mailbox.py` and `actor/runtime.py`) so full mailboxes reject overflow messages to `dead_letters` (never silently dropping or overflowing), stopped actors route new sends directly to `dead_letters`, and `step_all()` drains messages fairly in round-robin causal order.",
        "files": {
            "actor/__init__.py": "",
            "actor/mailbox.py": '''from collections import deque
from dataclasses import dataclass

@dataclass(frozen=True)
class Envelope:
    sender: str
    target: str
    payload: object

class Mailbox:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.q: deque[Envelope] = deque()
        self.stopped = False

    def enqueue(self, env: Envelope) -> bool:
        if self.stopped:
            return False
        # BUG 1: uses `>` instead of `>=`, allowing capacity + 1 items!
        if len(self.q) > self.capacity:
            return False
        self.q.append(env)
        return True

    def pop(self) -> Envelope | None:
        return self.q.popleft() if self.q else None
''',
            "actor/runtime.py": '''from typing import Callable
from actor.mailbox import Envelope, Mailbox

class ActorRuntime:
    def __init__(self):
        self.boxes: dict[str, Mailbox] = {}
        self.handlers: dict[str, Callable[["ActorRuntime", Envelope], None]] = {}
        self.dead_letters: list[tuple[Envelope, str]] = []

    def spawn(self, name: str, handler: Callable[["ActorRuntime", Envelope], None], capacity: int = 4) -> None:
        self.boxes[name] = Mailbox(capacity)
        self.handlers[name] = handler

    def stop(self, name: str) -> None:
        if name in self.boxes:
            self.boxes[name].stopped = True
            # BUG 2: forgets to drain already-queued undelivered messages to dead_letters on stop!

    def send(self, sender: str, target: str, payload: object) -> bool:
        env = Envelope(sender, target, payload)
        box = self.boxes.get(target)
        if box is None:
            self.dead_letters.append((env, "unknown_target"))
            return False
        if box.stopped:
            self.dead_letters.append((env, "stopped"))
            return False
        if not box.enqueue(env):
            self.dead_letters.append((env, "mailbox_full"))
            return False
        return True

    def step_all(self, max_steps: int = 1000) -> int:
        processed = 0
        names = list(self.boxes.keys())
        while processed < max_steps:
            progressed = False
            for name in names:
                box = self.boxes[name]
                if box.stopped:
                    continue
                env = box.pop()
                if env is not None:
                    self.handlers[name](self, env)
                    processed += 1
                    progressed = True
            if not progressed:
                break
        return processed
''',
            "tests/test_actor.py": '''from actor.runtime import ActorRuntime

def test_capacity_strict_and_stop_drains_dead_letters():
    rt = ActorRuntime()
    seen = []
    rt.spawn("worker", lambda r, e: seen.append(e.payload), capacity=2)
    assert rt.send("sys", "worker", 1) is True
    assert rt.send("sys", "worker", 2) is True
    assert rt.send("sys", "worker", 3) is False  # capacity=2 enforced!
    assert len(rt.dead_letters) == 1 and rt.dead_letters[0][1] == "mailbox_full"

    rt.stop("worker")
    # Messages 1 and 2 were queued before stop -> must be flushed to dead_letters!
    assert [e.payload for e, r in rt.dead_letters if r == "stopped"] == [1, 2]
    assert rt.step_all() == 0 and seen == []
''',
        },
        "gold_edits": [
            ("actor/mailbox.py", '        # BUG 1: uses `>` instead of `>=`, allowing capacity + 1 items!\n        if len(self.q) > self.capacity:',
             '        if len(self.q) >= self.capacity:'),
            ("actor/runtime.py", '            self.boxes[name].stopped = True\n            # BUG 2: forgets to drain already-queued undelivered messages to dead_letters on stop!',
             '            box = self.boxes[name]\n            box.stopped = True\n            while True:\n                env = box.pop()\n                if env is None:\n                    break\n                self.dead_letters.append((env, "stopped"))'),
        ],
        "hidden_tests": '''
def test_hidden_actor_ping_pong():
    from actor.runtime import ActorRuntime
    rt = ActorRuntime()
    log = []
    def h_a(r, e):
        log.append(("a", e.payload))
        if e.payload < 3:
            r.send("a", "b", e.payload + 1)
    def h_b(r, e):
        log.append(("b", e.payload))
        r.send("b", "a", e.payload + 1)
    rt.spawn("a", h_a, capacity=4)
    rt.spawn("b", h_b, capacity=4)
    rt.send("sys", "a", 1)
    rt.step_all()
    assert log == [("a", 1), ("b", 2), ("a", 3)]
''',
    },
]
