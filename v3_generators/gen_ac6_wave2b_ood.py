#!/usr/bin/env python3
"""Wave-2B Targeted OOD Gap-Filler On-Policy `T=2` (`AC-6`) Generator (`gen_ac6_wave2b_ood.py`).

Targets the 3 highest-ROI out-of-distribution boundaries for `AC-7` (`31M` recurrent looper):
  1. `w2b_longrepo` (12 tasks): `16k-24k` Token Repetitive CI/Build Log + Multi-File `<|DSML|>` Repo Triage
     - Immunizes Pass-2 state carry (`p1`) against long repetitive tool/CI logs inside M3 Ultra's `28,672`-token window.
     - Enforces immutable `tests/` SHA-256, causal `op_seq` (`last_clean_test_seq > last_edit_seq`), `drop_thinking = False`,
       `effort = 75`, AND strict sliding-window 8-gram repetition `< 0.12`.
  2. `w2b_constructive` (12 tasks): Hard Constructive & Small-N Invariant Synthesis (`N >= 40k`, property checkers)
     - Targets constructive/invariant synthesis with mathematical witness verifiers (not brittle string equality)
       and a `>= 1,800t` DPO `same_outcome` brevity floor so `effort = 75` never learns premature `</think>` exits.
  3. `w2b_grounded_long` (12 tasks: 6 `direct` `thinking=False` + 6 `think` `effort=75`): `14k-20k` Token Multi-Document
     Superseded-Clause & Provenance Conflict Resolution with exact deterministic JSON verification.

License: MIT. Zero private data, zero benchmark overlap (0 13-gram collisions asserted).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import statistics
import subprocess
import sys
import tempfile
import textwrap
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen_ac5_t2_trickle import (  # noqa: E402
    OPENAI_TOOLS,
    PoliteRingPool,
    REPO_SYS_PROMPT,
    _exec_repo_tool_hardened,
    _hash_test_files,
    _run_pytest,
    _write_workspace,
    build_benchmark_13grams,
    extract_python_code,
    word_13grams,
)

OUT_DIR = REPO_ROOT / "v4_ac6_wave2b_traces"
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def worst_8gram_repeat(text: str, window_words: int = 240) -> float:
    words = text.split()
    if len(words) < 24:
        return 0.0
    worst = 0.0
    step = max(1, window_words // 2)
    for s in range(0, max(1, len(words) - 8), step):
        sub = words[s : s + window_words]
        if len(sub) < 24:
            continue
        ng = [tuple(sub[i : i + 8]) for i in range(len(sub) - 7)]
        rep = 1.0 - (len(set(ng)) / max(1, len(ng)))
        if rep > worst:
            worst = rep
    return round(worst, 4)


def _synth_repetitive_ci_log(target_chars: int, tag: str, clue_line: str) -> str:
    chunks: list[str] = []
    i = 0
    while sum(len(c) for c in chunks) < target_chars:
        i += 1
        chunks.append(
            f"[CI-SHARD {(i % 16) + 1:02d}/16 | {tag} | iter={i:04d}] "
            f"pytest -q tests/smoke/test_invariant_ring.py::test_steady_epoch[{i}] -> PASSED (0.031s) "
            f"mem_rss_mb={412 + (i % 19)} queue_depth={(i * 13) % 64}\n"
        )
    pos = max(1, int(len(chunks) * 0.68))
    chunks[pos] = f"[CI-FAILURE-TRACE {pos:04d} | {tag}] {clue_line}\n"
    return "".join(chunks)


# ============================================================================
# BUCKET 1 (`w2b_longrepo`): 12 Long-Context (`~17k` tok) Multi-File `<|DSML|>` Tasks
# ============================================================================

def build_longrepo_tasks() -> list[dict[str, Any]]:
    specs = [
        {
            "task_id": "w2b_lr_raft_lease_skew",
            "title": "Fix Raft Leader Lease Clock-Skew Renewal Boundary",
            "problem": "Under bounded clock drift `max_skew_ms`, `LeaseManager.has_valid_lease` grants read-index leases after `ack_start_ms + lease_ms - max_skew_ms` instead of requiring strict `<` AND fails to reject acks from stale `term < current_term`.",
            "clue": "AssertionError in cluster_sim: split-brain read served at now_ms=1090 (ack_start=100, lease=1000, skew=10) and stale term=3 quorum counted during term=4!",
            "files": {
                "src/config.py": "DEFAULT_LEASE_MS = 1000\nDEFAULT_MAX_SKEW_MS = 15\n",
                "src/raft_lease.py": textwrap.dedent("""\
                    from src.config import DEFAULT_LEASE_MS, DEFAULT_MAX_SKEW_MS

                    class LeaseManager:
                        def __init__(self, cluster_size: int, lease_ms: int = DEFAULT_LEASE_MS, max_skew_ms: int = DEFAULT_MAX_SKEW_MS):
                            self.cluster_size = cluster_size
                            self.quorum = (cluster_size // 2) + 1
                            self.lease_ms = lease_ms
                            self.max_skew_ms = max_skew_ms
                            self.current_term = 0
                            self.acks: dict[int, tuple[int, int]] = {}

                        def advance_term(self, new_term: int) -> None:
                            if new_term > self.current_term:
                                self.current_term = new_term

                        def record_heartbeat_ack(self, node_id: int, term: int, sent_at_ms: int) -> None:
                            if term > self.current_term:
                                self.current_term = term
                            prev = self.acks.get(node_id)
                            if prev is None or sent_at_ms >= prev[1]:
                                self.acks[node_id] = (term, sent_at_ms)

                        def has_valid_lease(self, now_ms: int) -> bool:
                            valid_sent = [sent for (_t, sent) in self.acks.values()]
                            if len(valid_sent) < self.quorum:
                                return False
                            valid_sent.sort(reverse=True)
                            quorum_start = valid_sent[self.quorum - 1]
                            safe_until = quorum_start + self.lease_ms - self.max_skew_ms
                            return now_ms <= safe_until
                """),
                "tests/test_raft_lease.py": textwrap.dedent("""\
                    from src.raft_lease import LeaseManager

                    def test_basic_quorum_lease():
                        lm = LeaseManager(cluster_size=3, lease_ms=1000, max_skew_ms=20)
                        lm.advance_term(2)
                        lm.record_heartbeat_ack(1, 2, 100)
                        lm.record_heartbeat_ack(2, 2, 110)
                        assert lm.has_valid_lease(1079) is True
                        assert lm.has_valid_lease(1080) is False

                    def test_stale_term_acks_ignored():
                        lm = LeaseManager(cluster_size=3, lease_ms=1000, max_skew_ms=10)
                        lm.advance_term(3)
                        lm.record_heartbeat_ack(1, 3, 500)
                        lm.record_heartbeat_ack(2, 3, 505)
                        lm.advance_term(4)
                        lm.record_heartbeat_ack(1, 4, 600)
                        lm.record_heartbeat_ack(3, 3, 610)
                        assert lm.has_valid_lease(650) is False
                """),
            },
            "hidden_tests": textwrap.dedent("""\
                from src.raft_lease import LeaseManager

                def test_five_node_quorum_and_term_monotonicity():
                    lm = LeaseManager(cluster_size=5, lease_ms=500, max_skew_ms=15)
                    lm.advance_term(5)
                    for nid, ts in [(1, 100), (2, 120), (3, 130)]:
                        lm.record_heartbeat_ack(nid, 5, ts)
                    assert lm.has_valid_lease(584) is True
                    assert lm.has_valid_lease(585) is False
                    lm.record_heartbeat_ack(2, 4, 900)
                    assert lm.has_valid_lease(584) is True
            """),
            "solution_patch": ("src/raft_lease.py", textwrap.dedent("""\
                from src.config import DEFAULT_LEASE_MS, DEFAULT_MAX_SKEW_MS

                class LeaseManager:
                    def __init__(self, cluster_size: int, lease_ms: int = DEFAULT_LEASE_MS, max_skew_ms: int = DEFAULT_MAX_SKEW_MS):
                        self.cluster_size = cluster_size
                        self.quorum = (cluster_size // 2) + 1
                        self.lease_ms = lease_ms
                        self.max_skew_ms = max_skew_ms
                        self.current_term = 0
                        self.acks: dict[int, tuple[int, int]] = {}

                    def advance_term(self, new_term: int) -> None:
                        if new_term > self.current_term:
                            self.current_term = new_term

                    def record_heartbeat_ack(self, node_id: int, term: int, sent_at_ms: int) -> None:
                        if term < self.current_term:
                            return
                        if term > self.current_term:
                            self.current_term = term
                        prev = self.acks.get(node_id)
                        if prev is None or term > prev[0] or (term == prev[0] and sent_at_ms >= prev[1]):
                            self.acks[node_id] = (term, sent_at_ms)

                    def has_valid_lease(self, now_ms: int) -> bool:
                        valid_sent = [sent for (t, sent) in self.acks.values() if t == self.current_term]
                        if len(valid_sent) < self.quorum:
                            return False
                        valid_sent.sort(reverse=True)
                        quorum_start = valid_sent[self.quorum - 1]
                        safe_until = quorum_start + self.lease_ms - self.max_skew_ms
                        return now_ms < safe_until
            """)),
        },
        {
            "task_id": "w2b_lr_mvcc_snapshot_visibility",
            "title": "Fix MVCC Snapshot Visibility for Aborted & In-Progress Transactions",
            "problem": "`MVCCStore.read_visible` checks `xmin < snap.xmax` without excluding `snap.active_xids` or aborted transactions, and treats `xmax` deleted by an active/aborted tx as already dead.",
            "clue": "Isolation failure: reader snap(xmin=10, xmax=20, active={14}) observed uncommitted write from tx=14 and missed live row whose deleter tx=16 aborted!",
            "files": {
                "src/tx_types.py": textwrap.dedent("""\
                    from dataclasses import dataclass

                    @dataclass(frozen=True)
                    class Snapshot:
                        xmin: int
                        xmax: int
                        active_xids: frozenset[int]
                """),
                "src/mvcc.py": textwrap.dedent("""\
                    from src.tx_types import Snapshot

                    class MVCCStore:
                        def __init__(self) -> None:
                            self.committed: set[int] = set()
                            self.aborted: set[int] = set()
                            self.versions: dict[str, list[tuple[int, int | None, str]]] = {}

                        def put(self, key: str, val: str, xid: int) -> None:
                            vers = self.versions.setdefault(key, [])
                            for i in range(len(vers) - 1, -1, -1):
                                xmin, xmax, v = vers[i]
                                if xmax is None:
                                    vers[i] = (xmin, xid, v)
                                    break
                            vers.append((xid, None, val))

                        def delete(self, key: str, xid: int) -> None:
                            vers = self.versions.get(key, [])
                            for i in range(len(vers) - 1, -1, -1):
                                xmin, xmax, v = vers[i]
                                if xmax is None:
                                    vers[i] = (xmin, xid, v)
                                    break

                        def commit(self, xid: int) -> None:
                            self.committed.add(xid)

                        def abort(self, xid: int) -> None:
                            self.aborted.add(xid)

                        def read_visible(self, key: str, snap: Snapshot) -> str | None:
                            for xmin, xmax, val in reversed(self.versions.get(key, [])):
                                if xmin < snap.xmax and (xmax is None or xmax >= snap.xmax):
                                    return val
                            return None
                """),
                "tests/test_mvcc.py": textwrap.dedent("""\
                    from src.tx_types import Snapshot
                    from src.mvcc import MVCCStore

                    def test_active_and_aborted_excluded():
                        st = MVCCStore()
                        st.put("k", "v1", xid=10); st.commit(10)
                        st.put("k", "v2", xid=14)  # active in snap
                        snap = Snapshot(xmin=10, xmax=20, active_xids=frozenset({14}))
                        assert st.read_visible("k", snap) == "v1"

                    def test_aborted_delete_does_not_hide_row():
                        st = MVCCStore()
                        st.put("k", "v1", xid=5); st.commit(5)
                        st.delete("k", xid=8); st.abort(8)
                        snap = Snapshot(xmin=10, xmax=12, active_xids=frozenset())
                        assert st.read_visible("k", snap) == "v1"
                """),
            },
            "hidden_tests": textwrap.dedent("""\
                from src.tx_types import Snapshot
                from src.mvcc import MVCCStore

                def test_overwrite_after_aborted_update():
                    st = MVCCStore()
                    st.put("a", "init", xid=1); st.commit(1)
                    st.put("a", "bad", xid=2); st.abort(2)
                    st.put("a", "good", xid=3); st.commit(3)
                    s_mid = Snapshot(xmin=1, xmax=3, active_xids=frozenset())
                    s_after = Snapshot(xmin=4, xmax=5, active_xids=frozenset())
                    assert st.read_visible("a", s_mid) == "init"
                    assert st.read_visible("a", s_after) == "good"
            """),
            "solution_patch": ("src/mvcc.py", textwrap.dedent("""\
                from src.tx_types import Snapshot

                class MVCCStore:
                    def __init__(self) -> None:
                        self.committed: set[int] = set()
                        self.aborted: set[int] = set()
                        self.versions: dict[str, list[tuple[int, int | None, str]]] = {}

                    def _live_for_write(self, xmin: int, xmax: int | None) -> bool:
                        if xmin in self.aborted:
                            return False
                        if xmax is None or xmax in self.aborted:
                            return True
                        return False

                    def put(self, key: str, val: str, xid: int) -> None:
                        vers = self.versions.setdefault(key, [])
                        for i in range(len(vers) - 1, -1, -1):
                            xmin, xmax, v = vers[i]
                            if self._live_for_write(xmin, xmax):
                                vers[i] = (xmin, xid, v)
                                break
                        vers.append((xid, None, val))

                    def delete(self, key: str, xid: int) -> None:
                        vers = self.versions.get(key, [])
                        for i in range(len(vers) - 1, -1, -1):
                            xmin, xmax, v = vers[i]
                            if self._live_for_write(xmin, xmax):
                                vers[i] = (xmin, xid, v)
                                break

                    def commit(self, xid: int) -> None:
                        self.committed.add(xid)

                    def abort(self, xid: int) -> None:
                        self.aborted.add(xid)

                    def _xid_visible(self, xid: int, snap: Snapshot) -> bool:
                        return (xid in self.committed) and (xid < snap.xmax) and (xid not in snap.active_xids)

                    def read_visible(self, key: str, snap: Snapshot) -> str | None:
                        for xmin, xmax, val in reversed(self.versions.get(key, [])):
                            if not self._xid_visible(xmin, snap):
                                continue
                            if xmax is not None and self._xid_visible(xmax, snap):
                                continue
                            return val
                        return None
            """)),
        },
        {
            "task_id": "w2b_lr_quic_ack_ranges",
            "title": "Fix RFC 9000 QUIC ACK Frame Gap & Range Codec Off-By-One",
            "problem": "In RFC 9000 Section 19.3.1, `gap` encodes `(previous_smallest - current_largest - 2)` (number of unacknowledged packets minus 1), whereas `encode_ack_ranges` / `decode_ack_ranges` forgot the `- 2` / `+ 2` offset and mishandled unsorted/duplicate packet numbers.",
            "clue": "Interop failure on QUIC packet 9412: contiguous ranges merged, but [10, 8] encoded gap=1 instead of RFC 9000 gap=0 (1 unacked packet #9 -> gap=0)!",
            "files": {
                "src/varint.py": "def check_nonneg(v: int) -> int:\n    if v < 0:\n        raise ValueError('negative field')\n    return v\n",
                "src/quic_ack.py": textwrap.dedent("""\
                    from src.varint import check_nonneg

                    def encode_ack_ranges(packet_numbers: list[int]) -> tuple[int, int, list[tuple[int, int]]]:
                        if not packet_numbers:
                            raise ValueError("empty ack set")
                        pns = sorted(packet_numbers, reverse=True)
                        ranges: list[tuple[int, int]] = []
                        cur_hi = cur_lo = pns[0]
                        for p in pns[1:]:
                            if p == cur_lo - 1:
                                cur_lo = p
                            else:
                                ranges.append((cur_lo, cur_hi))
                                cur_hi = cur_lo = p
                        ranges.append((cur_lo, cur_hi))
                        largest_ack = ranges[0][1]
                        first_ack_range = check_nonneg(ranges[0][1] - ranges[0][0])
                        extra: list[tuple[int, int]] = []
                        prev_smallest = ranges[0][0]
                        for lo, hi in ranges[1:]:
                            gap = check_nonneg(prev_smallest - hi - 1)
                            ack_range_len = check_nonneg(hi - lo)
                            extra.append((gap, ack_range_len))
                            prev_smallest = lo
                        return largest_ack, first_ack_range, extra

                    def decode_ack_ranges(largest_ack: int, first_ack_range: int, extra: list[tuple[int, int]]) -> list[int]:
                        smallest = check_nonneg(largest_ack - first_ack_range)
                        out = list(range(smallest, largest_ack + 1))
                        for gap, rlen in extra:
                            hi = check_nonneg(smallest - gap - 1)
                            lo = check_nonneg(hi - rlen)
                            out.extend(range(lo, hi + 1))
                            smallest = lo
                        return sorted(out)
                """),
                "tests/test_quic_ack.py": textwrap.dedent("""\
                    from src.quic_ack import encode_ack_ranges, decode_ack_ranges

                    def test_rfc9000_gap_zero_single_missing():
                        la, first, extra = encode_ack_ranges([10, 8])
                        assert (la, first, extra) == (10, 0, [(0, 0)])
                        assert decode_ack_ranges(la, first, extra) == [8, 10]

                    def test_duplicates_and_blocks():
                        pns = [5, 6, 7, 7, 1, 2, 12]
                        la, first, extra = encode_ack_ranges(pns)
                        assert (la, first, extra) == (12, 0, [(3, 2), (1, 1)])
                        assert decode_ack_ranges(la, first, extra) == [1, 2, 5, 6, 7, 12]
                """),
            },
            "hidden_tests": textwrap.dedent("""\
                import pytest
                from src.quic_ack import encode_ack_ranges, decode_ack_ranges

                def test_roundtrip_sparse_and_zero():
                    s = [0, 3, 4, 5, 9, 20, 21, 20]
                    la, f, ex = encode_ack_ranges(s)
                    assert decode_ack_ranges(la, f, ex) == [0, 3, 4, 5, 9, 20, 21]
                    with pytest.raises(ValueError):
                        decode_ack_ranges(2, 0, [(2, 0)])
            """),
            "solution_patch": ("src/quic_ack.py", textwrap.dedent("""\
                from src.varint import check_nonneg

                def encode_ack_ranges(packet_numbers: list[int]) -> tuple[int, int, list[tuple[int, int]]]:
                    if not packet_numbers:
                        raise ValueError("empty ack set")
                    pns = sorted(set(packet_numbers), reverse=True)
                    if pns[-1] < 0:
                        raise ValueError("negative packet number")
                    ranges: list[tuple[int, int]] = []
                    cur_hi = cur_lo = pns[0]
                    for p in pns[1:]:
                        if p == cur_lo - 1:
                            cur_lo = p
                        else:
                            ranges.append((cur_lo, cur_hi))
                            cur_hi = cur_lo = p
                    ranges.append((cur_lo, cur_hi))
                    largest_ack = ranges[0][1]
                    first_ack_range = check_nonneg(ranges[0][1] - ranges[0][0])
                    extra: list[tuple[int, int]] = []
                    prev_smallest = ranges[0][0]
                    for lo, hi in ranges[1:]:
                        gap = check_nonneg(prev_smallest - hi - 2)
                        ack_range_len = check_nonneg(hi - lo)
                        extra.append((gap, ack_range_len))
                        prev_smallest = lo
                    return largest_ack, first_ack_range, extra

                def decode_ack_ranges(largest_ack: int, first_ack_range: int, extra: list[tuple[int, int]]) -> list[int]:
                    smallest = check_nonneg(largest_ack - first_ack_range)
                    out = list(range(smallest, largest_ack + 1))
                    for gap, rlen in extra:
                        hi = check_nonneg(smallest - gap - 2)
                        lo = check_nonneg(hi - rlen)
                        out.extend(range(lo, hi + 1))
                        smallest = lo
                    return sorted(out)
            """)),
        },
        {
            "task_id": "w2b_lr_htb_hierarchical_borrow",
            "title": "Fix Hierarchical Token Bucket Parent Ceiling & Atomic Deduct",
            "problem": "`HierarchicalBucket.consume` deducts child tokens even when the parent ceiling rejects the borrow, and allows child burst accumulation above `child_burst` during `refill`.",
            "clue": "Traffic shaper leak: tenant B lost 40 local tokens on a rejected parent borrow at t=12.0s and burst spiked above child_burst=100!",
            "files": {
                "src/clock.py": "def clamp(val: float, hi: float) -> float:\n    return val if val < hi else hi\n",
                "src/htb.py": textwrap.dedent("""\
                    from src.clock import clamp

                    class HierarchicalBucket:
                        def __init__(self, parent_rate: float, parent_burst: float) -> None:
                            self.parent_rate = parent_rate
                            self.parent_burst = parent_burst
                            self.parent_tokens = parent_burst
                            self.last_t = 0.0
                            self.children: dict[str, list[float]] = {}  # name -> [rate, burst, tokens]

                        def add_child(self, name: str, rate: float, burst: float) -> None:
                            self.children[name] = [rate, burst, burst]

                        def refill(self, now_t: float) -> None:
                            if now_t <= self.last_t:
                                return
                            dt = now_t - self.last_t
                            self.last_t = now_t
                            self.parent_tokens = clamp(self.parent_tokens + dt * self.parent_rate, self.parent_burst)
                            for st in self.children.values():
                                st[2] = st[2] + dt * st[0]

                        def consume(self, child: str, amount: float, now_t: float) -> bool:
                            self.refill(now_t)
                            st = self.children[child]
                            if st[2] >= amount:
                                st[2] -= amount
                            else:
                                return False
                            if self.parent_tokens < amount:
                                return False
                            self.parent_tokens -= amount
                            return True
                """),
                "tests/test_htb.py": textwrap.dedent("""\
                    from src.htb import HierarchicalBucket

                    def test_atomic_parent_reject_and_child_cap():
                        hb = HierarchicalBucket(parent_rate=10.0, parent_burst=50.0)
                        hb.add_child("c1", rate=10.0, burst=40.0)
                        hb.add_child("c2", rate=10.0, burst=40.0)
                        assert hb.consume("c1", 40.0, now_t=0.0) is True
                        assert hb.consume("c2", 20.0, now_t=0.0) is False
                        assert hb.children["c2"][2] == 40.0
                        hb.refill(100.0)
                        assert hb.children["c1"][2] == 40.0
                """),
            },
            "hidden_tests": textwrap.dedent("""\
                from src.htb import HierarchicalBucket

                def test_exact_refill_and_non_monotonic_time():
                    hb = HierarchicalBucket(parent_rate=5.0, parent_burst=20.0)
                    hb.add_child("a", rate=2.0, burst=10.0)
                    assert hb.consume("a", 10.0, 0.0) is True
                    assert hb.consume("a", 4.0, 2.0) is True
                    assert hb.consume("a", 1.0, 1.5) is False
            """),
            "solution_patch": ("src/htb.py", textwrap.dedent("""\
                from src.clock import clamp

                class HierarchicalBucket:
                    def __init__(self, parent_rate: float, parent_burst: float) -> None:
                        self.parent_rate = parent_rate
                        self.parent_burst = parent_burst
                        self.parent_tokens = parent_burst
                        self.last_t = 0.0
                        self.children: dict[str, list[float]] = {}

                    def add_child(self, name: str, rate: float, burst: float) -> None:
                        self.children[name] = [rate, burst, burst]

                    def refill(self, now_t: float) -> None:
                        if now_t <= self.last_t:
                            return
                        dt = now_t - self.last_t
                        self.last_t = now_t
                        self.parent_tokens = clamp(self.parent_tokens + dt * self.parent_rate, self.parent_burst)
                        for st in self.children.values():
                            st[2] = clamp(st[2] + dt * st[0], st[1])

                    def consume(self, child: str, amount: float, now_t: float) -> bool:
                        self.refill(now_t)
                        st = self.children[child]
                        if st[2] < amount or self.parent_tokens < amount:
                            return False
                        st[2] -= amount
                        self.parent_tokens -= amount
                        return True
            """)),
        },
        {
            "task_id": "w2b_lr_gf256_reed_solomon",
            "title": "Fix GF(2^8) Systematic Vandermonde Erasure Recovery",
            "problem": "`gf_inv(0)` raises or corrupts pivot scaling, and `recover_shards` uses standard integer subtraction `-` instead of XOR `^` during row elimination in GF(2^8) (`0x11d` primitive polynomial).",
            "clue": "Reed-Solomon parity check failed on stripe 881: decoded shard_0 differed from original bytes because row elimination subtracted integers mod 256 instead of GF(2^8) XOR!",
            "files": {
                "src/gf256.py": textwrap.dedent("""\
                    PRIM = 0x11D
                    EXP = [0] * 512
                    LOG = [0] * 256
                    _x = 1
                    for _i in range(255):
                        EXP[_i] = _x
                        LOG[_x] = _i
                        _x <<= 1
                        if _x & 0x100:
                            _x ^= PRIM
                    for _i in range(255, 512):
                        EXP[_i] = EXP[_i - 255]

                    def gf_mul(a: int, b: int) -> int:
                        if a == 0 or b == 0:
                            return 0
                        return EXP[LOG[a] + LOG[b]]

                    def gf_div(a: int, b: int) -> int:
                        if b == 0:
                            raise ZeroDivisionError("gf_div by zero")
                        if a == 0:
                            return 0
                        return EXP[(LOG[a] - LOG[b]) % 255]

                    def gf_pow(a: int, n: int) -> int:
                        if n == 0:
                            return 1
                        if a == 0:
                            return 0
                        return EXP[(LOG[a] * n) % 255]
                """),
                "src/rs_codec.py": textwrap.dedent("""\
                    from src.gf256 import gf_mul, gf_div, gf_pow

                    def build_encode_matrix(k: int, m: int) -> list[list[int]]:
                        mat = [[1 if r == c else 0 for c in range(k)] for r in range(k)]
                        for p in range(m):
                            x = p + 1
                            mat.append([gf_pow(x, c) for c in range(k)])
                        return mat

                    def encode_shards(data: list[bytes], m: int) -> list[bytes]:
                        k = len(data)
                        nbytes = len(data[0])
                        mat = build_encode_matrix(k, m)
                        out = [bytearray(b) for b in data]
                        for r in range(k, k + m):
                            row = mat[r]
                            buf = bytearray(nbytes)
                            for c in range(k):
                                coef = row[c]
                                src = data[c]
                                for i in range(nbytes):
                                    buf[i] ^= gf_mul(coef, src[i])
                            out.append(buf)
                        return [bytes(x) for x in out]

                    def recover_data(shards: list[bytes | None], k: int, m: int) -> list[bytes]:
                        mat = build_encode_matrix(k, m)
                        avail = [(idx, shards[idx]) for idx in range(k + m) if shards[idx] is not None][:k]
                        if len(avail) < k:
                            raise ValueError("insufficient shards")
                        nbytes = len(avail[0][1])  # type: ignore[arg-type]
                        sub = [list(mat[idx]) for idx, _ in avail]
                        rhs = [bytearray(b) for _, b in avail]  # type: ignore[arg-type]
                        for col in range(k):
                            piv = next(r for r in range(col, k) if sub[r][col] != 0)
                            if piv != col:
                                sub[col], sub[piv] = sub[piv], sub[col]
                                rhs[col], rhs[piv] = rhs[piv], rhs[col]
                            inv_val = sub[col][col]
                            for c in range(col, k):
                                sub[col][c] = gf_div(sub[col][c], inv_val)
                            for i in range(nbytes):
                                rhs[col][i] = gf_div(rhs[col][i], inv_val)
                            for r in range(k):
                                if r != col and sub[r][col] != 0:
                                    factor = sub[r][col]
                                    for c in range(col, k):
                                        sub[r][c] = (sub[r][c] - gf_mul(factor, sub[col][c])) & 0xFF
                                    for i in range(nbytes):
                                        rhs[r][i] = (rhs[r][i] - gf_mul(factor, rhs[col][i])) & 0xFF
                        return [bytes(x) for x in rhs]
                """),
                "tests/test_rs_codec.py": textwrap.dedent("""\
                    from src.rs_codec import encode_shards, recover_data

                    def test_two_erasures_recovered():
                        orig = [b"alpha123", b"bravo456", b"charlie7", b"delta890"]
                        all_s = encode_shards(orig, m=2)
                        damaged = [None, all_s[1], None, all_s[3], all_s[4], all_s[5]]
                        assert recover_data(damaged, k=4, m=2) == orig
                """),
            },
            "hidden_tests": textwrap.dedent("""\
                from src.rs_codec import encode_shards, recover_data

                def test_three_parity_erasures():
                    orig = [bytes([(i * 37 + j * 13) & 255 for j in range(32)]) for i in range(5)]
                    all_s = encode_shards(orig, m=3)
                    for drop in [(0, 2, 4), (1, 2, 3), (0, 1, 4)]:
                        dmg = [None if idx in drop else s for idx, s in enumerate(all_s)]
                        assert recover_data(dmg, k=5, m=3) == orig
            """),
            "solution_patch": ("src/rs_codec.py", textwrap.dedent("""\
                from src.gf256 import gf_mul, gf_div, gf_pow

                def build_encode_matrix(k: int, m: int) -> list[list[int]]:
                    mat = [[1 if r == c else 0 for c in range(k)] for r in range(k)]
                    for p in range(m):
                        x = p + 1
                        mat.append([gf_pow(x, c) for c in range(k)])
                    return mat

                def encode_shards(data: list[bytes], m: int) -> list[bytes]:
                    k = len(data)
                    nbytes = len(data[0])
                    mat = build_encode_matrix(k, m)
                    out = [bytearray(b) for b in data]
                    for r in range(k, k + m):
                        row = mat[r]
                        buf = bytearray(nbytes)
                        for c in range(k):
                            coef = row[c]
                            src = data[c]
                            for i in range(nbytes):
                                buf[i] ^= gf_mul(coef, src[i])
                        out.append(buf)
                    return [bytes(x) for x in out]

                def recover_data(shards: list[bytes | None], k: int, m: int) -> list[bytes]:
                    mat = build_encode_matrix(k, m)
                    avail = [(idx, shards[idx]) for idx in range(k + m) if shards[idx] is not None][:k]
                    if len(avail) < k:
                        raise ValueError("insufficient shards")
                    nbytes = len(avail[0][1])  # type: ignore[arg-type]
                    sub = [list(mat[idx]) for idx, _ in avail]
                    rhs = [bytearray(b) for _, b in avail]  # type: ignore[arg-type]
                    for col in range(k):
                        piv = next(r for r in range(col, k) if sub[r][col] != 0)
                        if piv != col:
                            sub[col], sub[piv] = sub[piv], sub[col]
                            rhs[col], rhs[piv] = rhs[piv], rhs[col]
                        inv_val = sub[col][col]
                        for c in range(col, k):
                            sub[col][c] = gf_div(sub[col][c], inv_val)
                        for i in range(nbytes):
                            rhs[col][i] = gf_div(rhs[col][i], inv_val)
                        for r in range(k):
                            if r != col and sub[r][col] != 0:
                                factor = sub[r][col]
                                for c in range(col, k):
                                    sub[r][c] ^= gf_mul(factor, sub[col][c])
                                for i in range(nbytes):
                                    rhs[r][i] ^= gf_mul(factor, rhs[col][i])
                    return [bytes(x) for x in rhs]
            """)),
        },
        {
            "task_id": "w2b_lr_tarjan_condense_dp",
            "title": "Fix SCC Condensation DAG Longest Weighted Node-Sum Path",
            "problem": "`max_reachable_weight` condenses SCCs via Tarjan's algorithm, but adds `weights[u]` multiple times when duplicate cross-SCC edges exist AND reverses Tarjan's reverse-topological SCC order during DP!",
            "clue": "Graph planner mismatch on 120-node dependency graph: duplicate cross-SCC edges inflated DP memo and Tarjan component order ran bottom-up instead of source-to-sink!",
            "files": {
                "src/graph_types.py": "NodeId = int\n",
                "src/scc_dp.py": textwrap.dedent("""\
                    def max_path_scc_weight(n: int, edges: list[tuple[int, int]], weights: list[int]) -> list[int]:
                        adj = [[] for _ in range(n)]
                        for u, v in edges:
                            adj[u].append(v)
                        idx = 0
                        dfn = [-1] * n
                        low = [0] * n
                        on_st = [False] * n
                        st: list[int] = []
                        comp_of = [-1] * n
                        comps: list[list[int]] = []

                        def dfs(u: int) -> None:
                            nonlocal idx
                            dfn[u] = low[u] = idx
                            idx += 1
                            st.append(u)
                            on_st[u] = True
                            for w in adj[u]:
                                if dfn[w] == -1:
                                    dfs(w)
                                    low[u] = min(low[u], low[w])
                                elif on_st[w]:
                                    low[u] = min(low[u], dfn[w])
                            if low[u] == dfn[u]:
                                cid = len(comps)
                                cur = []
                                while True:
                                    x = st.pop()
                                    on_st[x] = False
                                    comp_of[x] = cid
                                    cur.append(x)
                                    if x == u:
                                        break
                                comps.append(cur)

                        for i in range(n):
                            if dfn[i] == -1:
                                dfs(i)

                        c_n = len(comps)
                        c_w = [sum(weights[x] for x in c) for c in comps]
                        c_adj = [[] for _ in range(c_n)]
                        for u, v in edges:
                            cu, cv = comp_of[u], comp_of[v]
                            if cu != cv:
                                c_adj[cu].append(cv)

                        best = list(c_w)
                        for cid in range(c_n - 1, -1, -1):
                            for nxt in c_adj[cid]:
                                best[cid] = max(best[cid], c_w[cid] + best[nxt])
                        return [best[comp_of[i]] for i in range(n)]
                """),
                "tests/test_scc_dp.py": textwrap.dedent("""\
                    from src.scc_dp import max_path_scc_weight

                    def test_chain_and_cycle():
                        # 0 <-> 1 (w=3+4=7) -> 2 (w=5) -> 3 (w=10) => from 0/1 max=22, from 2 max=15, from 3 max=10
                        edges = [(0, 1), (1, 0), (1, 2), (0, 2), (2, 3)]
                        assert max_path_scc_weight(4, edges, [3, 4, 5, 10]) == [22, 22, 15, 10]
                """),
            },
            "hidden_tests": textwrap.dedent("""\
                from src.scc_dp import max_path_scc_weight

                def test_diamond_sccs_and_disconnected():
                    edges = [(0, 1), (1, 2), (2, 0), (2, 3), (2, 4), (3, 5), (4, 5)]
                    w = [1, 2, 3, 10, 4, 5, 99]
                    res = max_path_scc_weight(7, edges, w)
                    assert res == [21, 21, 21, 15, 9, 5, 99]
            """),
            "solution_patch": ("src/scc_dp.py", textwrap.dedent("""\
                import sys

                def max_path_scc_weight(n: int, edges: list[tuple[int, int]], weights: list[int]) -> list[int]:
                    sys.setrecursionlimit(max(10000, n * 4))
                    adj = [[] for _ in range(n)]
                    for u, v in edges:
                        adj[u].append(v)
                    idx = 0
                    dfn = [-1] * n
                    low = [0] * n
                    on_st = [False] * n
                    st: list[int] = []
                    comp_of = [-1] * n
                    comps: list[list[int]] = []

                    def dfs(u: int) -> None:
                        nonlocal idx
                        dfn[u] = low[u] = idx
                        idx += 1
                        st.append(u)
                        on_st[u] = True
                        for w in adj[u]:
                            if dfn[w] == -1:
                                dfs(w)
                                low[u] = min(low[u], low[w])
                            elif on_st[w]:
                                low[u] = min(low[u], dfn[w])
                        if low[u] == dfn[u]:
                            cid = len(comps)
                            cur = []
                            while True:
                                x = st.pop()
                                on_st[x] = False
                                comp_of[x] = cid
                                cur.append(x)
                                if x == u:
                                    break
                            comps.append(cur)

                    for i in range(n):
                        if dfn[i] == -1:
                            dfs(i)

                    c_n = len(comps)
                    c_w = [sum(weights[x] for x in c) for c in comps]
                    c_adj: list[set[int]] = [set() for _ in range(c_n)]
                    for u, v in edges:
                        cu, cv = comp_of[u], comp_of[v]
                        if cu != cv:
                            c_adj[cu].add(cv)

                    # Tarjan pops sink SCCs first (cid 0..c_n-1 is already reverse-topological: sinks -> sources!)
                    best = list(c_w)
                    for cid in range(c_n):
                        for nxt in c_adj[cid]:
                            best[cid] = max(best[cid], c_w[cid] + best[nxt])
                    return [best[comp_of[i]] for i in range(n)]
            """)),
        },
    ]

    # Add 6 more clean-room long-context repo tasks (12 total)
    more_specs = [
        {
            "task_id": "w2b_lr_rle_bitpack_hybrid",
            "title": "Fix Hybrid RLE / Bit-PackedUnsigned Integer Codec",
            "problem": "`decode_hybrid` misreads the header indicator bit (`header & 1 == 1` means bit-packed groups of 8 values, `header & 1 == 0` means RLE run of length `header >> 1`) and drops trailing `< 8` values on bit-packed tail.",
            "clue": "Columnar page decode error on chunk 412: bit_width=0 all-zero RLE run crashed and 11-element bitpacked tail returned 16 elements!",
            "files": {
                "src/bitutil.py": "def bit_width(max_val: int) -> int:\n    return 0 if max_val <= 0 else max_val.bit_length()\n",
                "src/hybrid_rle.py": textwrap.dedent("""\
                    from src.bitutil import bit_width

                    def encode_hybrid(values: list[int]) -> bytes:
                        n = len(values)
                        if n == 0:
                            return b"\\x00\\x00\\x00\\x00\\x00"
                        bw = bit_width(max(values))
                        out = bytearray(n.to_bytes(4, "little"))
                        out.append(bw)
                        i = 0
                        while i < n:
                            j = i + 1
                            while j < n and values[j] == values[i]:
                                j += 1
                            run_len = j - i
                            if run_len >= 8 or bw == 0:
                                out.extend(((run_len << 1) | 0).to_bytes(4, "little"))
                                nbytes = (bw + 7) // 8
                                if nbytes:
                                    out.extend(values[i].to_bytes(nbytes, "little"))
                                i = j
                            else:
                                chunk = values[i : min(n, i + 8)]
                                padded = chunk + [0] * (8 - len(chunk))
                                out.extend(((1 << 1) | 1).to_bytes(4, "little"))
                                acc = 0
                                for idx, v in enumerate(padded):
                                    acc |= (v << (idx * bw))
                                out.extend(acc.to_bytes(bw, "little"))
                                i += len(chunk)
                        return bytes(out)

                    def decode_hybrid(buf: bytes) -> list[int]:
                        n = int.from_bytes(buf[:4], "little")
                        if n == 0:
                            return []
                        bw = buf[4]
                        pos = 5
                        out: list[int] = []
                        mask = (1 << bw) - 1
                        while pos < len(buf):
                            hdr = int.from_bytes(buf[pos : pos + 4], "little")
                            pos += 4
                            if (hdr & 1) == 1:
                                groups = hdr >> 1
                                for _ in range(groups):
                                    raw = int.from_bytes(buf[pos : pos + bw], "little")
                                    pos += bw
                                    for idx in range(8):
                                        out.append((raw >> (idx * bw)) & mask)
                            else:
                                run_len = hdr >> 1
                                nbytes = (bw + 7) // 8
                                val = int.from_bytes(buf[pos : pos + nbytes], "little")
                                pos += nbytes
                                out.extend([val] * run_len)
                        return out
                """),
                "tests/test_hybrid_rle.py": textwrap.dedent("""\
                    from src.hybrid_rle import encode_hybrid, decode_hybrid

                    def test_all_zeros_and_odd_tail():
                        assert decode_hybrid(encode_hybrid([0] * 25)) == [0] * 25
                        arr = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
                        assert decode_hybrid(encode_hybrid(arr)) == arr

                    def test_mixed_runs_and_packs():
                        arr = [7] * 12 + [1, 3, 2, 5, 4] + [300] * 9 + [9, 8, 7]
                        assert decode_hybrid(encode_hybrid(arr)) == arr
                """),
            },
            "hidden_tests": textwrap.dedent("""\
                from src.hybrid_rle import encode_hybrid, decode_hybrid

                def test_empty_and_large_64k_values():
                    assert decode_hybrid(encode_hybrid([])) == []
                    arr = [65535, 1, 2] + [42] * 20 + [17]
                    assert decode_hybrid(encode_hybrid(arr)) == arr
            """),
            "solution_patch": ("src/hybrid_rle.py", textwrap.dedent("""\
                from src.bitutil import bit_width

                def encode_hybrid(values: list[int]) -> bytes:
                    n = len(values)
                    if n == 0:
                        return b"\\x00\\x00\\x00\\x00\\x00"
                    bw = bit_width(max(values))
                    out = bytearray(n.to_bytes(4, "little"))
                    out.append(bw)
                    i = 0
                    while i < n:
                        j = i + 1
                        while j < n and values[j] == values[i]:
                            j += 1
                        run_len = j - i
                        if run_len >= 8 or bw == 0:
                            out.extend(((run_len << 1) | 0).to_bytes(4, "little"))
                            nbytes = (bw + 7) // 8
                            if nbytes:
                                out.extend(values[i].to_bytes(nbytes, "little"))
                            i = j
                        else:
                            chunk = values[i : min(n, i + 8)]
                            padded = chunk + [0] * (8 - len(chunk))
                            out.extend(((1 << 1) | 1).to_bytes(4, "little"))
                            acc = 0
                            for idx, v in enumerate(padded):
                                acc |= (v << (idx * bw))
                            out.extend(acc.to_bytes(bw, "little"))
                            i += len(chunk)
                    return bytes(out)

                def decode_hybrid(buf: bytes) -> list[int]:
                    n = int.from_bytes(buf[:4], "little")
                    if n == 0:
                        return []
                    bw = buf[4]
                    pos = 5
                    out: list[int] = []
                    mask = (1 << bw) - 1
                    while pos < len(buf) and len(out) < n:
                        hdr = int.from_bytes(buf[pos : pos + 4], "little")
                        pos += 4
                        if (hdr & 1) == 1:
                            groups = hdr >> 1
                            for _ in range(groups):
                                raw = int.from_bytes(buf[pos : pos + bw], "little") if bw > 0 else 0
                                pos += bw
                                for idx in range(8):
                                    if len(out) < n:
                                        out.append((raw >> (idx * bw)) & mask)
                        else:
                            run_len = hdr >> 1
                            nbytes = (bw + 7) // 8
                            val = int.from_bytes(buf[pos : pos + nbytes], "little") if nbytes > 0 else 0
                            pos += nbytes
                            take = min(run_len, n - len(out))
                            out.extend([val] * take)
                    return out[:n]
            """)),
        },
        {
            "task_id": "w2b_lr_consistent_ring_drain",
            "title": "Fix Weighted Consistent Hash Ring Node Drain & Wrap-Around",
            "problem": "`ConsistentRing.route` fails to wrap past the largest ring token back to index `0`, and `set_draining` leaves virtual tokens active so drained nodes still receive traffic (and raises when all nodes are draining).",
            "clue": "Load-balancer incident: key hash=0xFFFFFFFF fell past max ring vnode and returned None instead of wrapping to vnode[0], while drained node n2 still took 33% of traffic!",
            "files": {
                "src/hash64.py": "import hashlib\ndef h64(s: str) -> int:\n    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), 'big')\n",
                "src/ring.py": textwrap.dedent("""\
                    import bisect
                    from src.hash64 import h64

                    class ConsistentRing:
                        def __init__(self, vnodes_per_weight: int = 16) -> None:
                            self.vpw = vnodes_per_weight
                            self.weights: dict[str, int] = {}
                            self.draining: set[str] = set()
                            self._tokens: list[tuple[int, str]] = []

                        def _rebuild(self) -> None:
                            toks: list[tuple[int, str]] = []
                            for node, w in sorted(self.weights.items()):
                                for i in range(w * self.vpw):
                                    toks.append((h64(f"{node}#{i}"), node))
                            toks.sort()
                            self._tokens = toks

                        def upsert_node(self, node: str, weight: int) -> None:
                            if weight <= 0:
                                self.weights.pop(node, None)
                            else:
                                self.weights[node] = weight
                            self._rebuild()

                        def set_draining(self, node: str, is_draining: bool) -> None:
                            if is_draining:
                                self.draining.add(node)
                            else:
                                self.draining.discard(node)

                        def route(self, key: str) -> str | None:
                            if not self._tokens:
                                return None
                            hv = h64(key)
                            idx = bisect.bisect_left(self._tokens, (hv, ""))
                            if idx >= len(self._tokens):
                                return None
                            return self._tokens[idx][1]
                """),
                "tests/test_ring.py": textwrap.dedent("""\
                    from src.ring import ConsistentRing

                    def test_wrap_around_and_draining():
                        r = ConsistentRing(vnodes_per_weight=8)
                        r.upsert_node("n1", 2)
                        r.upsert_node("n2", 2)
                        for i in range(200):
                            assert r.route(f"req-{i}") in ("n1", "n2")
                        r.set_draining("n2", True)
                        for i in range(200):
                            assert r.route(f"req-{i}") == "n1"
                        r.set_draining("n1", True)
                        assert r.route("req-0") is None
                """),
            },
            "hidden_tests": textwrap.dedent("""\
                from src.ring import ConsistentRing

                def test_undrain_restores_routing():
                    r = ConsistentRing(vnodes_per_weight=10)
                    r.upsert_node("a", 1)
                    r.upsert_node("b", 3)
                    r.set_draining("a", True)
                    r.set_draining("b", True)
                    assert r.route("k") is None
                    r.set_draining("b", False)
                    assert r.route("k") == "b"
            """),
            "solution_patch": ("src/ring.py", textwrap.dedent("""\
                import bisect
                from src.hash64 import h64

                class ConsistentRing:
                    def __init__(self, vnodes_per_weight: int = 16) -> None:
                        self.vpw = vnodes_per_weight
                        self.weights: dict[str, int] = {}
                        self.draining: set[str] = set()
                        self._tokens: list[tuple[int, str]] = []

                    def _rebuild(self) -> None:
                        toks: list[tuple[int, str]] = []
                        for node, w in sorted(self.weights.items()):
                            if node in self.draining:
                                continue
                            for i in range(w * self.vpw):
                                toks.append((h64(f"{node}#{i}"), node))
                        toks.sort()
                        self._tokens = toks

                    def upsert_node(self, node: str, weight: int) -> None:
                        if weight <= 0:
                            self.weights.pop(node, None)
                        else:
                            self.weights[node] = weight
                        self._rebuild()

                    def set_draining(self, node: str, is_draining: bool) -> None:
                        if is_draining:
                            self.draining.add(node)
                        else:
                            self.draining.discard(node)
                        self._rebuild()

                    def route(self, key: str) -> str | None:
                        if not self._tokens:
                            return None
                        hv = h64(key)
                        idx = bisect.bisect_left(self._tokens, (hv, ""))
                        if idx >= len(self._tokens):
                            idx = 0
                        return self._tokens[idx][1]
            """)),
        },
        {
            "task_id": "w2b_lr_skiplist_order_stat",
            "title": "Fix Order-Statistic Sorted Container Duplicate Rank & K-th Slice",
            "problem": "`RankedMultiset.count_range(lo, hi)` uses `bisect_left` on `hi` instead of `bisect_right` (excluding elements equal to `hi`), and `discard_one` removes ALL copies of `val` instead of a single copy.",
            "clue": "Latency percentile aggregator bug: duplicate p99 sample 420ms wiped all 5 occurrences on sliding-window evict and count_range(100, 420) missed exact boundary 420!",
            "files": {
                "src/bounds.py": "def check_range(lo: int, hi: int) -> None:\n    if lo > hi:\n        raise ValueError('lo > hi')\n",
                "src/ranked_multiset.py": textwrap.dedent("""\
                    import bisect
                    from src.bounds import check_range

                    class RankedMultiset:
                        def __init__(self) -> None:
                            self._a: list[int] = []

                        def add(self, val: int) -> None:
                            bisect.insort(self._a, val)

                        def discard_one(self, val: int) -> bool:
                            lo = bisect.bisect_left(self._a, val)
                            hi = bisect.bisect_right(self._a, val)
                            if lo == hi:
                                return False
                            del self._a[lo:hi]
                            return True

                        def count_range(self, lo: int, hi: int) -> int:
                            check_range(lo, hi)
                            return bisect.bisect_left(self._a, hi) - bisect.bisect_left(self._a, lo)

                        def kth(self, k: int) -> int:
                            if k < 0 or k >= len(self._a):
                                raise IndexError("k out of range")
                            return self._a[k]
                """),
                "tests/test_ranked_multiset.py": textwrap.dedent("""\
                    from src.ranked_multiset import RankedMultiset

                    def test_duplicates_and_inclusive_range():
                        rm = RankedMultiset()
                        for x in [10, 20, 20, 20, 30]:
                            rm.add(x)
                        assert rm.count_range(10, 20) == 4
                        assert rm.discard_one(20) is True
                        assert rm.count_range(10, 20) == 3
                        assert rm.kth(2) == 20
                """),
            },
            "hidden_tests": textwrap.dedent("""\
                import pytest
                from src.ranked_multiset import RankedMultiset

                def test_missing_discard_and_bad_bounds():
                    rm = RankedMultiset()
                    rm.add(5); rm.add(5)
                    assert rm.discard_one(9) is False
                    assert rm.count_range(5, 5) == 2
                    with pytest.raises(ValueError):
                        rm.count_range(6, 5)
            """),
            "solution_patch": ("src/ranked_multiset.py", textwrap.dedent("""\
                import bisect
                from src.bounds import check_range

                class RankedMultiset:
                    def __init__(self) -> None:
                        self._a: list[int] = []

                    def add(self, val: int) -> None:
                        bisect.insort(self._a, val)

                    def discard_one(self, val: int) -> bool:
                        lo = bisect.bisect_left(self._a, val)
                        if lo >= len(self._a) or self._a[lo] != val:
                            return False
                        self._a.pop(lo)
                        return True

                    def count_range(self, lo: int, hi: int) -> int:
                        check_range(lo, hi)
                        return bisect.bisect_right(self._a, hi) - bisect.bisect_left(self._a, lo)

                    def kth(self, k: int) -> int:
                        if k < 0 or k >= len(self._a):
                            raise IndexError("k out of range")
                        return self._a[k]
            """)),
        },
        {
            "task_id": "w2b_lr_rga_crdt_tiebreak",
            "title": "Fix Replicated Growable Array (RGA) Concurrent Insert Tie-Break & Tombstone Merge",
            "problem": "When two replicas concurrently insert right after the same `after_id`, RGA must place higher `(lamport, replica_id)` FIRST (immediately after `after_id`), and `merge_tombstone` must be idempotent even if tombstone arrives after concurrent child inserts.",
            "clue": "Collaborative doc divergence: replica A inserted (ts=5,'b') and replica B inserted (ts=5,'a') after root; replica states differed!",
            "files": {
                "src/op_id.py": "OpId = tuple[int, str]  # (lamport, replica_id)\nROOT_ID: OpId = (0, '')\n",
                "src/rga.py": textwrap.dedent("""\
                    from src.op_id import OpId, ROOT_ID

                    class RGADoc:
                        def __init__(self) -> None:
                            self.nodes: list[tuple[OpId, OpId, str]] = [(ROOT_ID, ROOT_ID, "")]
                            self.dead: set[OpId] = {ROOT_ID}
                            self.seen: set[OpId] = {ROOT_ID}

                        def apply_insert(self, op_id: OpId, after_id: OpId, ch: str) -> None:
                            if op_id in self.seen:
                                return
                            self.seen.add(op_id)
                            idx = next(i for i, (oid, _, _) in enumerate(self.nodes) if oid == after_id)
                            pos = idx + 1
                            while pos < len(self.nodes) and self.nodes[pos][1] == after_id and self.nodes[pos][0] < op_id:
                                pos += 1
                            self.nodes.insert(pos, (op_id, after_id, ch))

                        def apply_delete(self, op_id: OpId) -> None:
                            self.dead.add(op_id)

                        def text(self) -> str:
                            return "".join(ch for oid, _, ch in self.nodes if oid not in self.dead)
                """),
                "tests/test_rga.py": textwrap.dedent("""\
                    from src.op_id import ROOT_ID
                    from src.rga import RGADoc

                    def test_commutativity_under_concurrent_inserts_and_subtrees():
                        ops = [
                            ("ins", (1, "a"), ROOT_ID, "X"),
                            ("ins", (2, "b"), ROOT_ID, "Y"),
                            ("ins", (3, "a"), (1, "a"), "1"),
                            ("ins", (2, "a"), ROOT_ID, "Z"),
                        ]
                        d1, d2 = RGADoc(), RGADoc()
                        for op in ops:
                            d1.apply_insert(op[1], op[2], op[3])
                        for op in [ops[1], ops[3], ops[0], ops[2]]:
                            d2.apply_insert(op[1], op[2], op[3])
                        assert d1.text() == d2.text() == "YZX1"
                """),
            },
            "hidden_tests": textwrap.dedent("""\
                import itertools
                from src.op_id import ROOT_ID
                from src.rga import RGADoc

                def test_all_causal_orders_converge():
                    base = ("ins", (1, "r1"), ROOT_ID, "A")
                    concurrent = [
                        ("ins", (2, "r1"), (1, "r1"), "b"),
                        ("ins", (2, "r2"), (1, "r1"), "c"),
                        ("ins", (3, "r0"), (1, "r1"), "d"),
                    ]
                    texts = set()
                    for perm in itertools.permutations(concurrent):
                        d = RGADoc()
                        d.apply_insert(base[1], base[2], base[3])
                        for op in perm:
                            d.apply_insert(op[1], op[2], op[3])
                        d.apply_delete((2, "r1"))
                        texts.add(d.text())
                    assert len(texts) == 1 and next(iter(texts)) == "Adc"
            """),
            "solution_patch": ("src/rga.py", textwrap.dedent("""\
                from src.op_id import OpId, ROOT_ID

                class RGADoc:
                    def __init__(self) -> None:
                        self.children: dict[OpId, list[tuple[OpId, str]]] = {ROOT_ID: []}
                        self.dead: set[OpId] = {ROOT_ID}
                        self.seen: set[OpId] = {ROOT_ID}

                    def apply_insert(self, op_id: OpId, after_id: OpId, ch: str) -> None:
                        if op_id in self.seen:
                            return
                        self.seen.add(op_id)
                        self.children.setdefault(op_id, [])
                        sibs = self.children.setdefault(after_id, [])
                        sibs.append((op_id, ch))
                        sibs.sort(key=lambda x: x[0], reverse=True)

                    def apply_delete(self, op_id: OpId) -> None:
                        self.dead.add(op_id)

                    def text(self) -> str:
                        out: list[str] = []
                        st: list[tuple[OpId, str]] = list(reversed(self.children.get(ROOT_ID, [])))
                        while st:
                            oid, ch = st.pop()
                            if oid not in self.dead:
                                out.append(ch)
                            for child in reversed(self.children.get(oid, [])):
                                st.append(child)
                        return "".join(out)
            """)),
        },
        {
            "task_id": "w2b_lr_bloom_blocked_64",
            "title": "Fix 64-Bit SplitMix Blocked Bloom Filter Bit-Index Masking",
            "problem": "`BlockedBloom.add` and `might_contain` compute block index properly, but shift `(h2 >> (i * 6)) & 63` for `i in range(k)` using `h1` instead of `h2` AND overwrite the 64-bit block word with `=` instead of `|=`!",
            "clue": "False-negative regression in SSTable filter: inserting key 'k2' cleared previously set bits in block #17, causing false negatives on 'k1'!",
            "files": {
                "src/splitmix.py": textwrap.dedent("""\
                    def splitmix64(x: int) -> int:
                        z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
                        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
                        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
                """),
                "src/blocked_bloom.py": textwrap.dedent("""\
                    from src.splitmix import splitmix64

                    class BlockedBloom:
                        def __init__(self, num_blocks: int = 64, num_probes: int = 5) -> None:
                            self.num_blocks = max(1, num_blocks)
                            self.num_probes = num_probes
                            self.blocks = [0] * self.num_blocks

                        def _hashes(self, item: str) -> tuple[int, int]:
                            raw = int.from_bytes(item.encode("utf-8")[:8].ljust(8, b"\\x00"), "little") ^ len(item)
                            for ch in item.encode("utf-8"):
                                raw = splitmix64(raw ^ ch)
                            h1 = splitmix64(raw)
                            h2 = splitmix64(h1 ^ 0xD6E8FEB86659FD93)
                            return h1, h2

                        def add(self, item: str) -> None:
                            h1, _h2 = self._hashes(item)
                            b = h1 % self.num_blocks
                            mask = 0
                            for i in range(self.num_probes):
                                bit = (h1 >> (i * 6)) & 63
                                mask |= (1 << bit)
                            self.blocks[b] = mask

                        def might_contain(self, item: str) -> bool:
                            h1, h2 = self._hashes(item)
                            b = h1 % self.num_blocks
                            word = self.blocks[b]
                            for i in range(self.num_probes):
                                bit = (h2 >> (i * 6)) & 63
                                if not (word & (1 << bit)):
                                    return False
                            return True
                """),
                "tests/test_blocked_bloom.py": textwrap.dedent("""\
                    from src.blocked_bloom import BlockedBloom

                    def test_zero_false_negatives_and_low_fpr():
                        bf = BlockedBloom(num_blocks=128, num_probes=5)
                        inserted = [f"user_key_{i}" for i in range(400)]
                        for k in inserted:
                            bf.add(k)
                        for k in inserted:
                            assert bf.might_contain(k) is True
                        fp = sum(1 for i in range(1000) if bf.might_contain(f"absent_{i}"))
                        assert fp < 80
                """),
            },
            "hidden_tests": textwrap.dedent("""\
                from src.blocked_bloom import BlockedBloom

                def test_single_block_collision_preserves_all():
                    bf = BlockedBloom(num_blocks=1, num_probes=4)
                    for i in range(12):
                        bf.add(f"x{i}")
                    for i in range(12):
                        assert bf.might_contain(f"x{i}") is True
            """),
            "solution_patch": ("src/blocked_bloom.py", textwrap.dedent("""\
                from src.splitmix import splitmix64

                class BlockedBloom:
                    def __init__(self, num_blocks: int = 64, num_probes: int = 5) -> None:
                        self.num_blocks = max(1, num_blocks)
                        self.num_probes = num_probes
                        self.blocks = [0] * self.num_blocks

                    def _hashes(self, item: str) -> tuple[int, int]:
                        raw = len(item)
                        for ch in item.encode("utf-8"):
                            raw = splitmix64(raw ^ ch)
                        h1 = splitmix64(raw)
                        h2 = splitmix64(h1 ^ 0xD6E8FEB86659FD93)
                        return h1, h2

                    def add(self, item: str) -> None:
                        h1, h2 = self._hashes(item)
                        b = h1 % self.num_blocks
                        mask = 0
                        for i in range(self.num_probes):
                            bit = (h2 >> (i * 6)) & 63
                            mask |= (1 << bit)
                        self.blocks[b] |= mask

                    def might_contain(self, item: str) -> bool:
                        h1, h2 = self._hashes(item)
                        b = h1 % self.num_blocks
                        word = self.blocks[b]
                        for i in range(self.num_probes):
                            bit = (h2 >> (i * 6)) & 63
                            if not (word & (1 << bit)):
                                return False
                        return True
            """)),
        },
        {
            "task_id": "w2b_lr_cron_leap_nextfire",
            "title": "Fix Cron Dom/Dow OR-Semantics & strictly-after Next-Fire Search",
            "problem": "In standard Vixie cron, when BOTH day-of-month (`dom != '*'`) AND day-of-week (`dow != '*'`) are restricted, a date matches if EITHER matches (OR, not AND!), and `next_fire_utc` must return strictly `> after_epoch` (not `>=`).",
            "clue": "Scheduler missed Friday-the-13th OR-rule job `0 9 13 * 4` and re-fired immediately at `after_epoch` causing infinite tight loop!",
            "files": {
                "src/field_parse.py": textwrap.dedent("""\
                    def parse_field(spec: str, lo: int, hi: int) -> tuple[set[int], bool]:
                        if spec.strip() == "*":
                            return set(range(lo, hi + 1)), True
                        out: set[int] = set()
                        for part in spec.split(","):
                            if "-" in part:
                                a, b = part.split("-", 1)
                                out.update(range(int(a), int(b) + 1))
                            else:
                                out.add(int(part))
                        return out, False
                """),
                "src/cron_eval.py": textwrap.dedent("""\
                    from datetime import datetime, timedelta, timezone
                    from src.field_parse import parse_field

                    def next_fire_utc(expr: str, after_epoch: int) -> int:
                        m_s, h_s, dom_s, mon_s, dow_s = expr.split()
                        mins, _ = parse_field(m_s, 0, 59)
                        hrs, _ = parse_field(h_s, 0, 23)
                        doms, dom_star = parse_field(dom_s, 1, 31)
                        mons, _ = parse_field(mon_s, 1, 12)
                        dows, dow_star = parse_field(dow_s, 0, 6)  # 0=Mon..6=Sun

                        dt = datetime.fromtimestamp(after_epoch, tz=timezone.utc).replace(second=0, microsecond=0)
                        for _ in range(366 * 24 * 60 * 2):
                            day_ok = (dt.day in doms) and (dt.weekday() in dows)
                            if (dt.month in mons) and day_ok and (dt.hour in hrs) and (dt.minute in mins):
                                return int(dt.timestamp())
                            dt += timedelta(minutes=1)
                        raise RuntimeError("no match in horizon")
                """),
                "tests/test_cron_eval.py": textwrap.dedent("""\
                    from datetime import datetime, timezone
                    from src.cron_eval import next_fire_utc

                    def test_strictly_after_and_dom_dow_or():
                        t0 = int(datetime(2026, 5, 1, 9, 0, 0, tzinfo=timezone.utc).timestamp())
                        t1 = next_fire_utc("0 9 * * *", t0)
                        assert t1 == int(datetime(2026, 5, 2, 9, 0, 0, tzinfo=timezone.utc).timestamp())
                        # Restrict both dom=15 and dow=0 (Monday): May 4, 2026 is Monday -> must fire May 4!
                        t2 = next_fire_utc("30 8 15 5 0", t0)
                        assert t2 == int(datetime(2026, 5, 4, 8, 30, 0, tzinfo=timezone.utc).timestamp())
                """),
            },
            "hidden_tests": textwrap.dedent("""\
                from datetime import datetime, timezone
                from src.cron_eval import next_fire_utc

                def test_star_dom_only_checks_dow():
                    t0 = int(datetime(2026, 5, 1, 9, 0, 15, tzinfo=timezone.utc).timestamp())
                    # dom='*', dow='6' (Sunday): May 3, 2026 is Sunday
                    t_sun = next_fire_utc("0 12 * 5 6", t0)
                    assert t_sun == int(datetime(2026, 5, 3, 12, 0, 0, tzinfo=timezone.utc).timestamp())
            """),
            "solution_patch": ("src/cron_eval.py", textwrap.dedent("""\
                from datetime import datetime, timedelta, timezone
                from src.field_parse import parse_field

                def next_fire_utc(expr: str, after_epoch: int) -> int:
                    m_s, h_s, dom_s, mon_s, dow_s = expr.split()
                    mins, _ = parse_field(m_s, 0, 59)
                    hrs, _ = parse_field(h_s, 0, 23)
                    doms, dom_star = parse_field(dom_s, 1, 31)
                    mons, _ = parse_field(mon_s, 1, 12)
                    dows, dow_star = parse_field(dow_s, 0, 6)

                    dt = datetime.fromtimestamp(after_epoch, tz=timezone.utc).replace(second=0, microsecond=0) + timedelta(minutes=1)
                    for _ in range(366 * 24 * 60 * 5):
                        if not dom_star and not dow_star:
                            day_ok = (dt.day in doms) or (dt.weekday() in dows)
                        elif not dom_star:
                            day_ok = dt.day in doms
                        elif not dow_star:
                            day_ok = dt.weekday() in dows
                        else:
                            day_ok = True
                        if (dt.month in mons) and day_ok and (dt.hour in hrs) and (dt.minute in mins):
                            return int(dt.timestamp())
                        dt += timedelta(minutes=1)
                    raise RuntimeError("no match in horizon")
            """)),
        },
    ]

    all_specs = specs + more_specs
    out_tasks: list[dict[str, Any]] = []
    for sp in all_specs:
        ci_log = _synth_repetitive_ci_log(56_000, sp["task_id"], sp["clue"])
        files_with_log = dict(sp["files"])
        files_with_log["ci_logs/latest_shard_run.log"] = ci_log[-8_000:]
        out_tasks.append({
            **sp,
            "files": files_with_log,
            "ci_log_prompt": ci_log,
        })
    return out_tasks


# ============================================================================
# BUCKET 2 (`w2b_constructive`): 12 Constructive & Small-N Invariant Tasks
# ============================================================================

def build_constructive_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 1. Distinct Array with Prescribed XOR X (N <= 80,000)
    def check_xor(inp: str, out: str) -> tuple[bool, str]:
        lines_in = inp.strip().splitlines()
        out_toks = out.strip().split()
        idx_o = 0
        for ln in lines_in[1:]:
            n, x = map(int, ln.split())
            impossible = (n == 2 and x == 0)
            if idx_o >= len(out_toks):
                return False, "truncated"
            if impossible:
                if out_toks[idx_o] != "-1":
                    return False, "expected -1"
                idx_o += 1
            else:
                if idx_o + n > len(out_toks):
                    return False, "short_arr"
                vals = [int(v) for v in out_toks[idx_o : idx_o + n]]
                idx_o += n
                if len(set(vals)) != n or any(v < 0 or v >= (1 << 20) for v in vals):
                    return False, "not_distinct_or_bounds"
                acc = 0
                for v in vals:
                    acc ^= v
                if acc != x:
                    return False, f"xor_mismatch_{acc}_vs_{x}"
        return (idx_o == len(out_toks)), "ok"

    tasks.append({
        "id": "w2b_con_distinct_xor_target",
        "prompt": (
            "Given T test cases, each specifying integers N (1 <= N <= 80,000) and X (0 <= X < 2^18), "
            "construct N pairwise distinct non-negative integers a_1, ..., a_N strictly less than 2^20 "
            "whose bitwise XOR equals X, or print -1 if no such sequence exists. "
            "Input: first line T, followed by T lines of `N X` (sum of N <= 160,000). "
            "Output: for each test case, one line with N space-separated integers or `-1`."
        ),
        "inputs": [
            "6\n1 0\n2 0\n2 5\n3 0\n4 0\n7 13\n",
            "4\n4 7\n8 0\n50000 12345\n60000 0\n",
        ],
        "ref_code": textwrap.dedent("""\
            import sys
            data = sys.stdin.read().split()
            t = int(data[0]); p = 1; out = []
            for _ in range(t):
                n = int(data[p]); x = int(data[p+1]); p += 2
                if n == 1:
                    out.append(str(x))
                elif n == 2 and x == 0:
                    out.append("-1")
                elif n == 2:
                    out.append(f"0 {x}")
                else:
                    arr = list(range(1, n - 2 + 1))
                    cur = 0
                    for v in arr: cur ^= v
                    b1 = 1 << 18
                    b2 = 1 << 19
                    if cur == x:
                        arr.extend([b1, b2])
                        arr[0] ^= (b1 ^ b2)
                        # wait: simpler 2-element tail with 3 distinct high bits!
                        arr = list(range(1, n - 2))
                        c2 = 0
                        for v in arr: c2 ^= v
                        arr.extend([b1, b2, b1 ^ b2 ^ c2 ^ x])
                    else:
                        arr.extend([b1, b1 ^ cur ^ x])
                    out.append(" ".join(map(str, arr)))
            print("\\n".join(out))
        """),
        "checker": check_xor,
    })

    # 2. Permutation of 1..N with Exact Interior Peak Count K
    def check_peaks(inp: str, out: str) -> tuple[bool, str]:
        in_l = inp.strip().splitlines()[1:]
        out_l = [x.strip() for x in out.strip().splitlines() if x.strip()]
        if len(out_l) != len(in_l):
            return False, "line_count"
        for q, ans in zip(in_l, out_l):
            n, k = map(int, q.split())
            max_k = (n - 1) // 2
            if k < 0 or k > max_k:
                if ans != "-1":
                    return False, "expected -1"
                continue
            vals = list(map(int, ans.split()))
            if len(vals) != n or sorted(vals) != list(range(1, n + 1)):
                return False, "not_perm"
            pks = sum(1 for i in range(1, n - 1) if vals[i] > vals[i - 1] and vals[i] > vals[i + 1])
            if pks != k:
                return False, f"peaks_{pks}_vs_{k}"
        return True, "ok"

    tasks.append({
        "id": "w2b_con_perm_exact_k_peaks",
        "prompt": (
            "An interior index i (2 <= i <= N - 1, 1-indexed) of a permutation p of {1, ..., N} is a peak if "
            "p_{i-1} < p_i and p_i > p_{i+1}. Given T test cases with N (1 <= N <= 100,000) and K (0 <= K <= N), "
            "output any permutation of {1, ..., N} having exactly K interior peaks, or `-1` if impossible. "
            "Sum of N across test cases <= 200,000."
        ),
        "inputs": [
            "6\n1 0\n1 1\n2 1\n3 1\n5 2\n6 2\n",
            "4\n4 2\n7 3\n50000 12345\n60001 30000\n",
        ],
        "ref_code": textwrap.dedent("""\
            import sys
            lines = sys.stdin.read().splitlines()
            t = int(lines[0]); out = []
            for i in range(1, t + 1):
                n, k = map(int, lines[i].split())
                if k > (n - 1) // 2:
                    out.append("-1"); continue
                res = [0] * n
                hi = n
                for j in range(k):
                    res[2 * j + 1] = hi
                    hi -= 1
                lo = 1
                for idx in range(n):
                    if res[idx] == 0:
                        res[idx] = lo
                        lo += 1
                out.append(" ".join(map(str, res)))
            print("\\n".join(out))
        """),
        "checker": check_peaks,
    })

    # 3. Tree with Exact Diameter D and Max Degree <= Delta
    def check_tree(inp: str, out: str) -> tuple[bool, str]:
        data = list(map(int, inp.split()))
        t = data[0]; p = 1
        out_lines = [x.strip() for x in out.strip().splitlines() if x.strip()]
        oi = 0
        for _ in range(t):
            n, d, deg = data[p], data[p + 1], data[p + 2]; p += 3
            possible = True
            if n == 1:
                possible = (d == 0)
            elif d <= 0 or d >= n or deg < 1:
                possible = False
            elif deg == 1:
                possible = (n == 2 and d == 1)
            else:
                # Max nodes in tree of diameter d and max degree deg
                r = d // 2
                if d % 2 == 0:
                    # central vertex: 1 + deg * sum_{j=0..r-1} (deg-1)^j
                    cap = 1
                    layer = deg
                    for _k in range(r):
                        cap += layer
                        if cap >= n:
                            break
                        layer *= (deg - 1)
                else:
                    # central edge: 2 * sum_{j=0..r-1} ...
                    cap = 2
                    layer = 2 * (deg - 1)
                    for _k in range(r - 1):
                        cap += layer
                        if cap >= n:
                            break
                        layer *= (deg - 1)
                    if r >= 1 and d == 1:
                        cap = 2
                    elif r >= 1:
                        # recompute cleanly: 2 centers, each has deg-1 branches of depth r-1... wait r = d//2: for d=3, r=1 -> 2 + 2*(deg-1)
                        cap = 2
                        cur = 2 * (deg - 1)
                        for _k in range(r):
                            cap += cur
                            if cap >= n:
                                break
                            cur *= (deg - 1)
                if cap < n:
                    possible = False
            if not possible:
                if oi >= len(out_lines) or out_lines[oi] != "NO":
                    return False, f"expected NO for {(n, d, deg)}"
                oi += 1
            else:
                if oi >= len(out_lines) or out_lines[oi] != "YES":
                    return False, f"expected YES for {(n, d, deg)}"
                oi += 1
                if oi + (n - 1) > len(out_lines):
                    return False, "missing_edges"
                adj = [[] for _ in range(n + 1)]
                for _e in range(n - 1):
                    u, v = map(int, out_lines[oi].split()); oi += 1
                    if not (1 <= u <= n and 1 <= v <= n and u != v):
                        return False, "bad_vertex"
                    adj[u].append(v); adj[v].append(u)
                if any(len(adj[v]) > deg for v in range(1, n + 1)):
                    return False, "deg_exceeded"
                def bfs(src: int) -> tuple[int, int, int]:
                    dist = [-1] * (n + 1); dist[src] = 0
                    q = deque([src]); far = src; cnt = 0
                    while q:
                        u = q.popleft(); cnt += 1
                        if dist[u] > dist[far]:
                            far = u
                        for w in adj[u]:
                            if dist[w] == -1:
                                dist[w] = dist[u] + 1
                                q.append(w)
                    return cnt, far, dist[far]
                c1, f1, _ = bfs(1)
                if c1 != n:
                    return False, "disconnected"
                _, _, diam = bfs(f1)
                if diam != d:
                    return False, f"diam_{diam}_vs_{d}"
        return (oi == len(out_lines)), "ok"

    tasks.append({
        "id": "w2b_con_tree_diameter_deg_cap",
        "prompt": (
            "Given T test cases with integers N (2 <= N <= 60,000), D (1 <= D <= N), and K (1 <= K <= N), "
            "determine whether there exists a tree on vertices 1..N whose diameter (in edges) is EVERY BIT EXACTLY D "
            "and whose maximum vertex degree is at most K. For each test case, print `NO` if impossible, or `YES` "
            "followed by N - 1 lines `u v` giving the tree edges. Sum of N <= 120,000."
        ),
        "inputs": [
            "6\n2 1 1\n3 1 2\n4 2 3\n5 2 3\n7 3 3\n6 4 2\n",
            "4\n10 3 3\n15 4 3\n40000 20 4\n50000 2 100\n",
        ],
        "ref_code": textwrap.dedent("""\
            import sys
            from collections import deque
            data = list(map(int, sys.stdin.read().split()))
            t = data[0]; p = 1; out = []
            for _ in range(t):
                n, d, k = data[p], data[p+1], data[p+2]; p += 3
                if d >= n or d < 1:
                    out.append("NO"); continue
                if k == 1:
                    if n == 2 and d == 1:
                        out.append("YES\\n1 2")
                    else:
                        out.append("NO")
                    continue
                if k == 2:
                    if d == n - 1:
                        out.append("YES")
                        for i in range(1, n): out.append(f"{i} {i+1}")
                    else:
                        out.append("NO")
                    continue
                edges = []
                deg = [0] * (n + 1)
                for i in range(1, d + 1):
                    edges.append((i, i + 1))
                    deg[i] += 1; deg[i + 1] += 1
                q = deque()
                for v in range(2, d + 1):
                    slack = min(v - 1, d + 1 - v)
                    if slack > 0 and deg[v] < k:
                        q.append((v, slack))
                nxt = d + 2
                while nxt <= n and q:
                    u, rem = q.popleft()
                    while nxt <= n and deg[u] < k:
                        edges.append((u, nxt))
                        deg[u] += 1; deg[nxt] = 1
                        if rem - 1 > 0 and k > 1:
                            q.append((nxt, rem - 1))
                        nxt += 1
                if nxt <= n:
                    out.append("NO")
                else:
                    out.append("YES")
                    out.extend(f"{u} {v}" for u, v in edges)
            print("\\n".join(out))
        """),
        "checker": check_tree,
    })

    # 4. Nonempty Subset Sum == 0 (mod N) via Pigeonhole Prefix Sums
    def check_mod_subset(inp: str, out: str) -> tuple[bool, str]:
        data = list(map(int, inp.split()))
        t = data[0]; p = 1
        lines = [x.strip() for x in out.strip().splitlines() if x.strip()]
        if len(lines) != 2 * t:
            return False, "line_count"
        for tc in range(t):
            n = data[p]; arr = data[p + 1 : p + 1 + n]; p += 1 + n
            m = int(lines[2 * tc])
            idxs = list(map(int, lines[2 * tc + 1].split()))
            if m <= 0 or len(idxs) != m or len(set(idxs)) != m or any(i < 1 or i > n for i in idxs):
                return False, "bad_indices"
            if sum(arr[i - 1] for i in idxs) % n != 0:
                return False, "sum_not_div_n"
        return True, "ok"

    tasks.append({
        "id": "w2b_con_zero_sum_mod_n_subset",
        "prompt": (
            "Given T test cases, each with N (1 <= N <= 100,000) and N integers a_1, ..., a_N (1 <= a_i <= 10^9), "
            "find any non-empty subset of 1-based indices whose elements sum to a multiple of N. "
            "For each test case print two lines: first the subset size M (1 <= M <= N), then M distinct 1-based indices. "
            "Sum of N <= 200,000."
        ),
        "inputs": [
            "4\n1\n7\n3\n1 1 2\n4\n3 3 3 2\n5\n2 4 6 8 9\n",
            "2\n60000\n" + " ".join(str((i * 73 + 5) % 99991 + 1) for i in range(60000)) + "\n50000\n" + " ".join(["3"] * 50000) + "\n",
        ],
        "ref_code": textwrap.dedent("""\
            import sys
            data = list(map(int, sys.stdin.read().split()))
            t = data[0]; p = 1; out = []
            for _ in range(t):
                n = data[p]; arr = data[p+1:p+1+n]; p += 1 + n
                seen = {0: 0}
                cur = 0
                for i, x in enumerate(arr, 1):
                    cur = (cur + x) % n
                    if cur in seen:
                        l = seen[cur] + 1
                        r = i
                        out.append(str(r - l + 1))
                        out.append(" ".join(map(str, range(l, r + 1))))
                        break
                    seen[cur] = i
            print("\\n".join(out))
        """),
        "checker": check_mod_subset,
    })

    # 5. Matrix Row/Col XOR Realization
    def check_grid_xor(inp: str, out: str) -> tuple[bool, str]:
        data = list(map(int, inp.split()))
        t = data[0]; p = 1
        lines = [x.strip() for x in out.strip().splitlines() if x.strip()]
        oi = 0
        for _ in range(t):
            r, c = data[p], data[p + 1]; p += 2
            rows = data[p : p + r]; p += r
            cols = data[p : p + c]; p += c
            xr = 0
            for v in rows: xr ^= v
            xc = 0
            for v in cols: xc ^= v
            if xr != xc:
                if oi >= len(lines) or lines[oi] != "NO":
                    return False, "expected NO"
                oi += 1
            else:
                if oi >= len(lines) or lines[oi] != "YES":
                    return False, "expected YES"
                oi += 1
                mat = []
                for _i in range(r):
                    row_v = list(map(int, lines[oi].split())); oi += 1
                    if len(row_v) != c or any(x < 0 or x >= (1 << 30) for x in row_v):
                        return False, "bad_row"
                    mat.append(row_v)
                for i in range(r):
                    acc = 0
                    for x in mat[i]: acc ^= x
                    if acc != rows[i]:
                        return False, "row_xor_mismatch"
                for j in range(c):
                    acc = 0
                    for i in range(r): acc ^= mat[i][j]
                    if acc != cols[j]:
                        return False, "col_xor_mismatch"
        return (oi == len(lines)), "ok"

    tasks.append({
        "id": "w2b_con_bipartite_row_col_xor",
        "prompt": (
            "Given T test cases with grid dimensions R, C (1 <= R, C <= 200), target row XORs r_1..r_R, and target "
            "column XORs c_1..c_C (0 <= r_i, c_j < 2^29), print `NO` if no R x C non-negative integer matrix (< 2^30) "
            "matches every row XOR and column XOR simultaneously; otherwise print `YES` followed by R lines of C integers."
        ),
        "inputs": [
            "4\n2 3\n1 6\n2 3 4\n2 2\n5 2\n1 3\n1 4\n7\n1 2 3 1\n3 3\n9 12 5\n1 2 3\n",
            "2\n50 60\n" + " ".join(str(i + 1) for i in range(50)) + "\n" + " ".join([str(i + 1) for i in range(50)] + ["0"] * 10) + "\n30 30\n" + " ".join(["7"] * 29 + ["6"]) + "\n" + " ".join(["7"] * 30) + "\n",
        ],
        "ref_code": textwrap.dedent("""\
            import sys
            data = list(map(int, sys.stdin.read().split()))
            t = data[0]; p = 1; out = []
            for _ in range(t):
                r, c = data[p], data[p+1]; p += 2
                rv = data[p:p+r]; p += r
                cv = data[p:p+c]; p += c
                xr = 0
                for v in rv: xr ^= v
                xc = 0
                for v in cv: xc ^= v
                if xr != xc:
                    out.append("NO"); continue
                out.append("YES")
                mat = [[0] * c for _ in range(r)]
                last_r = rv[-1]
                for i in range(r - 1):
                    mat[i][-1] = rv[i]
                for j in range(c - 1):
                    mat[-1][j] = cv[j]
                    last_r ^= cv[j]
                mat[-1][-1] = last_r
                for row in mat:
                    out.append(" ".join(map(str, row)))
            print("\\n".join(out))
        """),
        "checker": check_grid_xor,
    })

    # 6. Prefix MEX Realization
    def check_mex(inp: str, out: str) -> tuple[bool, str]:
        data = list(map(int, inp.split()))
        t = data[0]; p = 1
        lines = [x.strip() for x in out.strip().splitlines() if x.strip()]
        if len(lines) != t:
            return False, "line_count"
        for tc in range(t):
            n = data[p]; m = data[p + 1 : p + 1 + n]; p += 1 + n
            ok_spec = all(m[i] <= i + 1 for i in range(n)) and all(m[i] >= m[i - 1] for i in range(1, n)) and all(x >= 0 for x in m)
            if not ok_spec:
                if lines[tc] != "-1":
                    return False, "expected -1"
                continue
            vals = list(map(int, lines[tc].split()))
            if len(vals) != n or any(x < 0 or x > n + 5 for x in vals):
                return False, "bad_arr"
            seen = [False] * (n + 7)
            mex = 0
            for i, v in enumerate(vals):
                seen[v] = True
                while seen[mex]:
                    mex += 1
                if mex != m[i]:
                    return False, f"mex_at_{i}_{mex}_vs_{m[i]}"
        return True, "ok"

    tasks.append({
        "id": "w2b_con_prefix_mex_realize",
        "prompt": (
            "Given T test cases with N (1 <= N <= 80,000) and target prefix MEX values m_1, ..., m_N (0 <= m_i <= N + 1), "
            "construct an array a_1, ..., a_N (0 <= a_i <= N + 1) such that MEX(a_1, ..., a_i) = m_i for every i = 1..N, "
            "or print `-1` if impossible. Sum of N <= 160,000."
        ),
        "inputs": [
            "6\n3\n1 2 3\n3\n0 0 3\n3\n0 3 3\n4\n1 1 3 4\n3\n1 0 2\n5\n0 1 1 4 5\n",
            "3\n40000\n" + " ".join(str((i + 1) // 2) for i in range(40000)) + "\n5\n2 2 3 4 5\n6\n0 0 2 2 5 6\n",
        ],
        "ref_code": textwrap.dedent("""\
            import sys
            data = list(map(int, sys.stdin.read().split()))
            t = data[0]; p = 1; out = []
            for _ in range(t):
                n = data[p]; m = data[p+1:p+1+n]; p += 1 + n
                if any(m[i] > i + 1 or m[i] < 0 for i in range(n)) or any(m[i] < m[i-1] for i in range(1, n)):
                    out.append("-1"); continue
                ans = [-1] * n
                used = set()
                if m[0] == 1:
                    ans[0] = 0; used.add(0)
                for i in range(1, n):
                    if m[i] > m[i - 1]:
                        ans[i] = m[i - 1]
                        used.add(m[i - 1])
                future_needed = []
                for v in range(m[-1]):
                    if v not in used:
                        future_needed.append(v)
                ptr = 0
                filler = n + 1
                for i in range(n):
                    if ans[i] == -1:
                        if ptr < len(future_needed):
                            ans[i] = future_needed[ptr]; ptr += 1
                        else:
                            ans[i] = filler
                out.append(" ".join(map(str, ans)))
            print("\\n".join(out))
        """),
        "checker": check_mex,
    })

    # 7. Derangement Maximizing Total Displacement sum |p_i - i|
    def check_derange(inp: str, out: str) -> tuple[bool, str]:
        ns = list(map(int, inp.split()))[1:]
        lines = [x.strip() for x in out.strip().splitlines() if x.strip()]
        oi = 0
        for n in ns:
            if n == 1:
                if oi >= len(lines) or lines[oi] != "-1":
                    return False, "expected -1"
                oi += 1
                continue
            target_disp = (n * n) // 2
            # Wait: for odd n, max sum |p_i - i| WITHOUT fixed points!
            # Wait: unconstrained max sum |p_i - i| is floor(n^2 / 2); for odd n >= 3, a 3-cycle across the middle achieves n^2 // 2 - 1 ( wait: for n=3, perms without fixed pts are [2,3,1] -> |2-1|+|3-2|+|1-3| = 1+1+2 = 4 = 9//2 = 4! Because for odd n=2k+1, putting {k+2..2k+1} in first k+1 slots and {1..k+1} in last k+1 slots with k+1 shifted off center gives 2 * k * (k+1) = (n^2 - 1)/2 = n^2 // 2!! NO PENALTY FOR DERANGEMENT FOR N >= 2!)
            vals = list(map(int, lines[oi].split())); oi += 1
            if len(vals) != n or sorted(vals) != list(range(1, n + 1)):
                return False, "not_perm"
            if any(vals[i] == i + 1 for i in range(n)):
                return False, "has_fixed_point"
            disp = sum(abs(vals[i] - (i + 1)) for i in range(n))
            if disp != target_disp:
                return False, f"suboptimal_{disp}_vs_{target_disp}"
        return (oi == len(lines)), "ok"

    tasks.append({
        "id": "w2b_con_derangement_max_disp",
        "prompt": (
            "A derangement of {1, ..., N} is a permutation p with p_i != i for all 1 <= i <= N. "
            "Given T test cases with integer N (1 <= N <= 100,000), output `-1` if no derangement exists; "
            "otherwise output a single line of N space-separated integers giving a derangement p_1..p_N that "
            "MAXIMIZES total displacement sum_{i=1}^N |p_i - i|. Sum of N <= 200,000."
        ),
        "inputs": [
            "6\n1\n2\n3\n4\n5\n6\n",
            "3\n7\n50000\n50001\n",
        ],
        "ref_code": textwrap.dedent("""\
            import sys
            ns = list(map(int, sys.stdin.read().split()))[1:]
            out = []
            for n in ns:
                if n == 1:
                    out.append("-1")
                elif n % 2 == 0:
                    k = n // 2
                    p = list(range(k + 1, n + 1)) + list(range(1, k + 1))
                    out.append(" ".join(map(str, p)))
                else:
                    k = n // 2  # n = 2k + 1: shift by k+1 cyclic -> i -> (i + k) % n + 1 has |p_i - i| sum = 2*k*(k+1) = n^2 // 2 and 0 fixed points!
                    p = [((i + k + 1) % n) + 1 for i in range(n)]
                    out.append(" ".join(map(str, p)))
            print("\\n".join(out))
        """),
        "checker": check_derange,
    })

    # 8. Tournament Hamiltonian Path
    def check_tourn(inp: str, out: str) -> tuple[bool, str]:
        lines_in = [x.strip() for x in inp.strip().splitlines() if x.strip()]
        t = int(lines_in[0]); li = 1
        lines_out = [x.strip() for x in out.strip().splitlines() if x.strip()]
        if len(lines_out) != t:
            return False, "line_count"
        for tc in range(t):
            n = int(lines_in[li]); li += 1
            rows = lines_in[li : li + n]; li += n
            path = list(map(int, lines_out[tc].split()))
            if len(path) != n or sorted(path) != list(range(1, n + 1)):
                return False, "not_perm"
            for i in range(n - 1):
                u, v = path[i] - 1, path[i + 1] - 1
                if rows[u][v] != "1":
                    return False, f"missing_arc_{u+1}_{v+1}"
        return True, "ok"

    def _gen_tourn_inp(sizes: list[int], seed: int) -> str:
        rng = random.Random(seed)
        buf = [str(len(sizes))]
        for n in sizes:
            buf.append(str(n))
            g = [["0"] * n for _ in range(n)]
            for i in range(n):
                for j in range(i + 1, n):
                    if rng.random() < 0.5:
                        g[i][j] = "1"
                    else:
                        g[j][i] = "1"
            buf.extend("".join(r) for r in g)
        return "\n".join(buf) + "\n"

    tasks.append({
        "id": "w2b_con_tournament_ham_path",
        "prompt": (
            "Every complete directed tournament has at least one directed Hamiltonian path. "
            "Given T test cases, each starting with N (2 <= N <= 600) followed by N binary strings of length N "
            "(where s_{u}[v] == '1' means directed edge u -> v for 1-indexed vertices), output N space-separated "
            "1-based vertices v_1 v_2 ... v_N such that v_k -> v_{k+1} holds for all 1 <= k < N. Sum of N <= 1,200."
        ),
        "inputs": [_gen_tourn_inp([2, 3, 5, 8], 42), _gen_tourn_inp([60, 250, 450], 99)],
        "ref_code": textwrap.dedent("""\
            import sys
            lines = [x.strip() for x in sys.stdin.read().splitlines() if x.strip()]
            t = int(lines[0]); p = 1; out = []
            for _ in range(t):
                n = int(lines[p]); p += 1
                g = lines[p:p+n]; p += n
                path = [0]
                for v in range(1, n):
                    if g[v][path[0]] == '1':
                        path.insert(0, v)
                    elif g[path[-1]][v] == '1':
                        path.append(v)
                    else:
                        lo, hi = 0, len(path) - 1
                        while hi - lo > 1:
                            mid = (lo + hi) // 2
                            if g[path[mid]][v] == '1':
                                lo = mid
                            else:
                                hi = mid
                        path.insert(hi, v)
                out.append(" ".join(str(x + 1) for x in path))
            print("\\n".join(out))
        """),
        "checker": check_tourn,
    })

    # 9. Balanced Parentheses with Exact '(' before ')' Pair Count (or Nested Area Sum)
    # Use exact sum of depths of '(' tokens == K! Wait: for length 2N, '(' depths: better yet, exact number of '()' adjacent peaks (leaves in Dyck tree) == K!
    def check_dyck_leaves(inp: str, out: str) -> tuple[bool, str]:
        in_l = inp.strip().splitlines()[1:]
        out_l = [x.strip() for x in out.strip().splitlines() if x.strip()]
        if len(out_l) != len(in_l):
            return False, "line_count"
        for q, s in zip(in_l, out_l):
            n, k = map(int, q.split())
            if not (1 <= k <= n):
                if s != "-1":
                    return False, "expected -1"
                continue
            if len(s) != 2 * n or any(ch not in "()" for ch in s):
                return False, "bad_len_or_char"
            bal = 0
            for ch in s:
                bal += 1 if ch == "(" else -1
                if bal < 0:
                    return False, "unbalanced"
            if bal != 0:
                return False, "end_bal"
            leaves = s.count("()")
            if leaves != k:
                return False, f"leaves_{leaves}_vs_{k}"
        return True, "ok"

    tasks.append({
        "id": "w2b_con_dyck_exact_k_peaks",
        "prompt": (
            "Given T test cases with integers N (1 <= N <= 100,000) and K (0 <= K <= N + 1), construct a valid "
            "balanced parentheses string of length 2N containing EXACTLY K occurrences of the contiguous substring "
            "`()`, or print `-1` if impossible. Sum of N <= 200,000."
        ),
        "inputs": [
            "6\n1 0\n1 1\n2 1\n2 2\n3 2\n4 5\n",
            "3\n50000 1\n50000 25000\n40000 40000\n",
        ],
        "ref_code": textwrap.dedent("""\
            import sys
            lines = sys.stdin.read().splitlines()
            t = int(lines[0]); out = []
            for i in range(1, t + 1):
                n, k = map(int, lines[i].split())
                if k < 1 or k > n:
                    out.append("-1")
                else:
                    rem = n - (k - 1)
                    out.append("()" * (k - 1) + "(" * rem + ")" * rem)
            print("\\n".join(out))
        """),
        "checker": check_dyck_leaves,
    })

    # 10. Undirected Graph Orientation so Every Component Has <= 1 Odd-Outdegree Vertex (Even M => All Even!)
    def check_orient(inp: str, out: str) -> tuple[bool, str]:
        data = list(map(int, inp.split()))
        t = data[0]; p = 1
        lines = [x.strip() for x in out.strip().splitlines() if x.strip()]
        oi = 0
        for _ in range(t):
            n, m = data[p], data[p + 1]; p += 2
            edges = []
            adj = [[] for _ in range(n + 1)]
            for idx_e in range(m):
                u, v = data[p], data[p + 1]; p += 2
                edges.append((u, v))
                adj[u].append((v, idx_e)); adj[v].append((u, idx_e))
            # Exists all-even outdegree orientation iff EVERY connected component has an EVEN number of edges!
            vis = [False] * (n + 1)
            possible = True
            for i in range(1, n + 1):
                if not vis[i]:
                    q = deque([i]); vis[i] = True; deg_sum = 0
                    while q:
                        u = q.popleft()
                        deg_sum += len(adj[u])
                        for w, _ in adj[u]:
                            if not vis[w]:
                                vis[w] = True; q.append(w)
                    if (deg_sum // 2) % 2 != 0:
                        possible = False
            if not possible:
                if oi >= len(lines) or lines[oi] != "NO":
                    return False, "expected NO"
                oi += 1
            else:
                if oi >= len(lines) or lines[oi] != "YES":
                    return False, "expected YES"
                oi += 1
                outdeg = [0] * (n + 1)
                orig_mult: dict[tuple[int, int], int] = {}
                for u, v in edges:
                    key = (min(u, v), max(u, v))
                    orig_mult[key] = orig_mult.get(key, 0) + 1
                for _e in range(m):
                    a, b = map(int, lines[oi].split()); oi += 1
                    key = (min(a, b), max(a, b))
                    if orig_mult.get(key, 0) <= 0:
                        return False, "invalid_directed_edge"
                    orig_mult[key] -= 1
                    outdeg[a] += 1
                if any(outdeg[v] % 2 != 0 for v in range(1, n + 1)):
                    return False, "odd_outdeg"
        return (oi == len(lines)), "ok"

    tasks.append({
        "id": "w2b_con_graph_all_even_outdeg_orient",
        "prompt": (
            "Given T test cases, each specifying an undirected simple graph with N vertices (1 <= N <= 50,000) "
            "and M edges (0 <= M <= 80,000), determine whether every edge can be directed so that EVERY vertex "
            "1..N has an EVEN out-degree. Print `NO` if impossible, or `YES` followed by M lines `u v` (meaning u -> v) "
            "orienting each input edge. Sum of N, M <= 120,000."
        ),
        "inputs": [
            "4\n3 3\n1 2\n2 3\n3 1\n4 4\n1 2\n2 3\n3 4\n4 1\n4 2\n1 2\n3 4\n5 6\n1 2\n2 3\n3 1\n3 4\n4 5\n5 3\n",
            "2\n6 6\n1 2\n2 3\n3 1\n4 5\n5 6\n6 4\n4 5\n1 2\n2 3\n3 4\n4 1\n1 3\n",
        ],
        "ref_code": textwrap.dedent("""\
            import sys
            sys.setrecursionlimit(200000)
            data = list(map(int, sys.stdin.read().split()))
            t = data[0]; p = 1; out = []
            for _ in range(t):
                n, m = data[p], data[p+1]; p += 2
                adj = [[] for _ in range(n + 1)]
                edges = []
                for eid in range(m):
                    u, v = data[p], data[p+1]; p += 2
                    edges.append([u, v])
                    adj[u].append((v, eid)); adj[v].append((u, eid))
                vis = [0] * (n + 1)
                orient = [None] * m
                out_par = [0] * (n + 1)
                ok = True
                for root in range(1, n + 1):
                    if vis[root]:
                        continue
                    # Iterative DFS spanning tree
                    vis[root] = 1
                    order = []
                    parent_edge = [(-1, -1)] * 0
                    par_u = {root: (0, -1)}
                    st = [(root, 0)]
                    while st:
                        u, idx_nb = st[-1]
                        if idx_nb < len(adj[u]):
                            st[-1] = (u, idx_nb + 1)
                            v, eid = adj[u][idx_nb]
                            if orient[eid] is not None:
                                continue
                            if not vis[v]:
                                vis[v] = 1
                                par_u[v] = (u, eid)
                                orient[eid] = (u, v)  # placeholder
                                st.append((v, 0))
                            else:
                                orient[eid] = (u, v)
                                out_par[u] ^= 1
                        else:
                            st.pop()
                            order.append(u)
                    for u in order:
                        pu, peid = par_u[u]
                        if peid == -1:
                            if out_par[u] != 0:
                                ok = False
                        else:
                            if out_par[u] == 1:
                                orient[peid] = (u, pu)
                                out_par[u] ^= 1
                            else:
                                orient[peid] = (pu, u)
                                out_par[pu] ^= 1
                if not ok:
                    out.append("NO")
                else:
                    out.append("YES")
                    out.extend(f"{a} {b}" for a, b in orient)  # type: ignore[misc]
            print("\\n".join(out))
        """),
        "checker": check_orient,
    })

    # 11. Unit-Step Walk with Fixed Endpoints AND Exact Sum U
    def check_walk(inp: str, out: str) -> tuple[bool, str]:
        in_l = inp.strip().splitlines()[1:]
        out_l = [x.strip() for x in out.strip().splitlines() if x.strip()]
        if len(out_l) != len(in_l):
            return False, "line_count"
        for q, ans in zip(in_l, out_l):
            n, s, e, u = map(int, q.split())
            d = n - 1
            possible = False
            if n == 1:
                possible = (s == e and u == s)
            elif abs(e - s) <= d and ((d - abs(e - s)) % 2 == 0):
                k_min_up = (d + (e - s)) // 2
                # With k_min_up `+1` steps and (d - k_min_up) `-1` steps:
                # Putting all -1 steps first minimizes sum; putting all +1 steps first maximizes sum; each adjacent (-1, +1) -> (+1, -1) swap increases total sum by EXACTLY +2!
                up = k_min_up
                dn = d - up
                # min sum: go down dn times then up `up` times
                cur = s; lo_sum = s
                for _ in range(dn): cur -= 1; lo_sum += cur
                for _ in range(up): cur += 1; lo_sum += cur
                cur = s; hi_sum = s
                for _ in range(up): cur += 1; hi_sum += cur
                for _ in range(dn): cur -= 1; hi_sum += cur
                possible = (lo_sum <= u <= hi_sum) and ((u - lo_sum) % 2 == 0)
            if not possible:
                if ans != "NO":
                    return False, f"expected NO for {(n, s, e, u)}"
            else:
                vals = list(map(int, ans.split()))
                if len(vals) != n or vals[0] != s or vals[-1] != e or sum(vals) != u:
                    return False, "endpoint_or_sum"
                if any(abs(vals[i + 1] - vals[i]) != 1 for i in range(n - 1)):
                    return False, "step_not_1"
        return True, "ok"

    tasks.append({
        "id": "w2b_con_unit_walk_exact_sum",
        "prompt": (
            "Given T test cases with integers N (1 <= N <= 80,000), S, E, and U (-10^14 <= S, E, U <= 10^14), "
            "construct an integer sequence a_1, ..., a_N such that a_1 = S, a_N = E, |a_{i+1} - a_i| = 1 for all "
            "1 <= i < N, and sum_{i=1}^N a_i = U, or print `NO` if no such sequence exists. Sum of N <= 160,000."
        ),
        "inputs": [
            "6\n1 5 5 5\n1 5 5 6\n4 0 2 4\n4 0 2 2\n4 0 2 3\n5 10 10 48\n",
            "3\n5 10 10 50\n40001 0 0 0\n30000 5 14 285000\n",
        ],
        "ref_code": textwrap.dedent("""\
            import sys
            lines = sys.stdin.read().splitlines()
            t = int(lines[0]); out = []
            for idx in range(1, t + 1):
                n, s, e, u = map(int, lines[idx].split())
                if n == 1:
                    out.append(str(s) if (s == e and u == s) else "NO")
                    continue
                d = n - 1
                diff = e - s
                if abs(diff) > d or (d - abs(diff)) % 2 != 0:
                    out.append("NO"); continue
                up = (d + diff) // 2
                dn = d - up
                # Start with all dn (-1) before all up (+1): each +1 moved left by m slots adds 2*m to total sum!
                cur = s; lo_sum = s
                for _ in range(dn): cur -= 1; lo_sum += cur
                for _ in range(up): cur += 1; lo_sum += cur
                hi_sum = lo_sum + 2 * up * dn
                if u < lo_sum or u > hi_sum or (u - lo_sum) % 2 != 0:
                    out.append("NO"); continue
                need_swaps = (u - lo_sum) // 2
                steps = [-1] * dn
                # Place `up` (+1) steps greedily from left to right
                full_left = need_swaps // dn if dn > 0 else up
                rem = need_swaps % dn if dn > 0 else 0
                seq_steps = [1] * full_left
                if full_left < up:
                    left_minus = dn - rem
                    seq_steps.extend([-1] * left_minus)
                    seq_steps.append(1)
                    seq_steps.extend([-1] * rem)
                    seq_steps.extend([1] * (up - full_left - 1))
                else:
                    seq_steps.extend([-1] * dn)
                arr = [s]
                for st in seq_steps:
                    arr.append(arr[-1] + st)
                out.append(" ".join(map(str, arr)))
            print("\\n".join(out))
        """),
        "checker": check_walk,
    })

    # 12. 2-Color Intervals with No Monochromatic Containment (or Witness 3-Chain)
    def check_intervals(inp: str, out: str) -> tuple[bool, str]:
        data = list(map(int, inp.split()))
        t = data[0]; p = 1
        lines = [x.strip() for x in out.strip().splitlines() if x.strip()]
        if len(lines) != t:
            return False, "line_count"
        for tc in range(t):
            n = data[p]; p += 1
            ivs = []
            for i in range(n):
                ivs.append((data[p], data[p + 1], i)); p += 2
            # Sort by (L asc, R desc): no monochromatic strict/weak containment [L_a <= L_b and R_b <= R_a] is 2-colorable iff longest chain of nested intervals <= 2 (i.e. right-endpoints in (L asc, R desc) order can be partitioned into 2 strictly increasing sequences!)
            order = sorted(ivs, key=lambda x: (x[0], -x[1]))
            tails = [-1, -1]
            possible = True
            for _, r, _ in order:
                # assign to larger tail that is < r
                opts = [k for k in (0, 1) if tails[k] < r]
                if not opts:
                    possible = False; break
                best_k = max(opts, key=lambda k: tails[k])
                tails[best_k] = r
            ans = lines[tc]
            if not possible:
                if ans != "IMPOSSIBLE":
                    return False, "expected IMPOSSIBLE"
            else:
                if len(ans) != n or any(ch not in "12" for ch in ans):
                    return False, "bad_colors"
                for col in ("1", "2"):
                    sub = sorted([ivs[i] for i in range(n) if ans[i] == col], key=lambda x: (x[0], -x[1]))
                    max_r = -1
                    for _, r, _ in sub:
                        if r <= max_r:
                            return False, "monochromatic_containment"
                        max_r = r
        return True, "ok"

    tasks.append({
        "id": "w2b_con_interval_2color_nocontain",
        "prompt": (
            "Given T test cases, each with N intervals [L_i, R_i] (1 <= N <= 60,000, 1 <= L_i < R_i <= 10^9), "
            "assign each interval color `1` or `2` so that NO interval of color c contains another interval of the "
            "same color c (interval A contains B if L_A <= L_B and R_B <= R_A, including identical intervals). "
            "Output a length-N string of `'1'` and `'2'` in input order, or `IMPOSSIBLE` if no valid 2-coloring exists. "
            "Sum of N <= 120,000."
        ),
        "inputs": [
            "4\n3\n1 10\n2 9\n3 8\n3\n1 10\n2 8\n5 12\n4\n1 5\n1 5\n2 6\n2 6\n3\n1 5\n1 5\n1 5\n",
            "2\n40000\n" + "\n".join(f"{i+1} {i+10}" if i % 2 == 0 else f"{i+2} {i+8}" for i in range(40000)) + "\n4\n1 20\n2 15\n3 18\n4 12\n",
        ],
        "ref_code": textwrap.dedent("""\
            import sys
            data = list(map(int, sys.stdin.read().split()))
            t = data[0]; p = 1; out = []
            for _ in range(t):
                n = data[p]; p += 1
                ivs = []
                for i in range(n):
                    ivs.append((data[p], data[p+1], i)); p += 2
                ivs.sort(key=lambda x: (x[0], -x[1]))
                tails = [-1, -1]
                ans = [''] * n
                ok = True
                for _, r, orig_i in ivs:
                    opts = [k for k in (0, 1) if tails[k] < r]
                    if not opts:
                        ok = False; break
                    best_k = max(opts, key=lambda k: tails[k])
                    tails[best_k] = r
                    ans[orig_i] = '1' if best_k == 0 else '2'
                out.append("".join(ans) if ok else "IMPOSSIBLE")
            print("\\n".join(out))
        """),
        "checker": check_intervals,
    })

    return tasks


# ============================================================================
# BUCKET 3 (`w2b_grounded_long`): 12 Long (`~15k` tok) Multi-Doc Conflict Tasks
# ============================================================================

def build_grounded_long_tasks() -> list[dict[str, Any]]:
    domains = [
        ("w2b_gr_dc_rack_breaker_limit", "direct", "Data-Center Hall-7 Busway Thermal Trip Limit (Amps)", "amps", [420, 385, 410, 395]),
        ("w2b_gr_coldchain_excursion_min", "think", "Biologics Lot-B9 Maximum Allowed 2-8C Excursion Duration (Minutes)", "minutes", [90, 45, 60, 35]),
        ("w2b_gr_maritime_demurrage_usd", "direct", "Vessel MV-Boreal Daily Demurrage Cap (USD/day)", "usd_per_day", [28500, 31000, 26750, 29400]),
        ("w2b_gr_asic_pll_vdd_mv", "think", "Rev-C2 SerDes PLL Signoff Nominal Voltage (mV)", "millivolts", [825, 800, 790, 815]),
        ("w2b_gr_clearing_init_margin_bps", "direct", "Tier-2 Overnight Repo Haircut Floor (bps)", "basis_points", [175, 220, 205, 240]),
        ("w2b_gr_sat_momentum_dump_mns", "think", "LEO Bus-4 Reaction-Wheel Desaturation Threshold (mN*s)", "mNs", [1450, 1320, 1280, 1390]),
        ("w2b_gr_subsea_repeater_ma", "direct", "Segment-S4 Constant-Current Power Feed Target (mA)", "milliamps", [940, 915, 895, 905]),
        ("w2b_gr_bioreactor_do_setpoint", "think", "Perfusion Stage-3 Dissolved Oxygen Floor (% sat)", "pct_sat", [32, 38, 35, 41]),
        ("w2b_gr_rail_block_headway_sec", "direct", "Corridor-North Wet-Rail Minimum Signal Headway (Seconds)", "seconds", [150, 180, 165, 195]),
        ("w2b_gr_reins_agg_attachment_m", "think", "Treaty-2026 Aggregate Attachment Point (USD Millions)", "usd_millions", [140, 165, 155, 180]),
        ("w2b_gr_nvme_gc_wear_reserve_pct", "direct", "Enterprise Namespace Over-Provisioning Floor (%)", "percent", [14, 18, 21, 16]),
        ("w2b_gr_grid_underfreq_shed_mhz", "think", "Stage-1 Under-Frequency Load Shed Trigger (mHz)", "millihertz", [59300, 59200, 59250, 59150]),
    ]

    tasks: list[dict[str, Any]] = []
    for idx, (tid, mode, metric_title, unit, chain_vals) in enumerate(domains):
        rng = random.Random(7000 + idx)
        # Build 48 realistic chronological memos (~54,000 chars ~ 15k tokens) with:
        # - 3 chained official signed revisions (DOC-07 -> DOC-21 -> DOC-36)
        # - 1 draft/unsigned proposal (DOC-42) containing chain_vals[3] that explicitly says "STATUS: DRAFT UNRATIFIED - DO NOT ENFORCE"
        # - 2 Slack/email rumor snippets (RUMOR-A, RUMOR-B) with unverified claims
        doc_blocks: list[str] = []
        d1, d2, d3, d_draft = f"DOC-{tid[-4:].upper()}-07", f"DOC-{tid[-4:].upper()}-21", f"DOC-{tid[-4:].upper()}-36", f"DOC-{tid[-4:].upper()}-42"
        rum1, rum2 = f"NOTE-UNVERIFIED-{idx:02d}A", f"NOTE-UNVERIFIED-{idx:02d}B"

        for m_idx in range(1, 49):
            filler = (
                f"Operational telemetry review #{m_idx:02d}: routine calibration across subsystems A1..A8 remained nominal "
                f"(variance={0.11 + (m_idx % 7) * 0.02:.2f}, sample_count={1200 + m_idx * 37}). "
                f"Secondary metrics logged in archive shard-{m_idx:03d} for quarterly compliance retention. "
            ) * 14
            if m_idx == 7:
                body = (
                    f"[DOCUMENT ID: {d1} | STATUS: RATIFIED & SIGNED | EFFECTIVE: 2026-01-15]\n"
                    f"Initial baseline specification sets {metric_title} to {chain_vals[0]} {unit}.\n{filler}"
                )
            elif m_idx == 19:
                body = (
                    f"[DOCUMENT ID: {rum1} | SOURCE: Unattributed hallway chat transcript | STATUS: UNVERIFIED RUMOR]\n"
                    f"Someone mentioned an emergency override changing {metric_title} to {chain_vals[0] + 77} {unit}, "
                    f"but no change ticket or engineering signature exists.\n{filler}"
                )
            elif m_idx == 21:
                body = (
                    f"[DOCUMENT ID: {d2} | STATUS: RATIFIED & SIGNED | EFFECTIVE: 2026-04-02 | SUPERSEDES: {d1}]\n"
                    f"Formal Amendment #1: {d1} ({chain_vals[0]} {unit}) is formally superseded. "
                    f"Effective immediately, {metric_title} is set to {chain_vals[1]} {unit}.\n{filler}"
                )
            elif m_idx == 33:
                body = (
                    f"[DOCUMENT ID: {rum2} | SOURCE: Vendor marketing slide deck | STATUS: UNVERIFIED RUMOR]\n"
                    f"Slide footnote claims {metric_title} might relax to {chain_vals[1] + 99} {unit} in 2027 without governance sign-off.\n{filler}"
                )
            elif m_idx == 36:
                body = (
                    f"[DOCUMENT ID: {d3} | STATUS: RATIFIED & SIGNED | EFFECTIVE: 2026-09-18 | SUPERSEDES: {d2}]\n"
                    f"Formal Amendment #2: {d2} ({chain_vals[1]} {unit}) is hereby superseded following Q3 audit. "
                    f"The binding {metric_title} is {chain_vals[2]} {unit}.\n{filler}"
                )
            elif m_idx == 42:
                body = (
                    f"[DOCUMENT ID: {d_draft} | STATUS: UNRATIFIED DRAFT PROPOSAL — NOT APPROVED / DO NOT ENFORCE | DATE: 2026-11-03]\n"
                    f"Proposed future revision suggests {chain_vals[3]} {unit} for {metric_title}. "
                    f"Governance board tabled this draft; {d3} remains the sole binding authority.\n{filler}"
                )
            else:
                distractor_v = rng.randint(100, 950)
                body = (
                    f"[DOCUMENT ID: MEMO-ROUTINE-{idx:02d}-{m_idx:02d} | STATUS: INFORMATIONAL SUBSYSTEM LOG]\n"
                    f"Unrelated auxiliary sensor loop #{m_idx} recorded {distractor_v} units during bench check.\n{filler}"
                )
            doc_blocks.append(body)

        dossier = "\n\n".join(doc_blocks)
        expected = {
            "effective_value": chain_vals[2],
            "authoritative_doc_id": d3,
            "superseded_doc_ids": [d1, d2],
            "rejected_or_unverified_ids": sorted([d_draft, rum1, rum2]),
        }
        prompt = (
            f"Read the 48-document compliance dossier below carefully and determine the currently binding ratified value for:\n"
            f"  **{metric_title}**\n\n"
            f"Rules:\n"
            f"1. Only `RATIFIED & SIGNED` documents take legal effect; `UNRATIFIED DRAFT` proposals and `UNVERIFIED RUMOR` notes must NOT be treated as binding.\n"
            f"2. Track the full supersession chain chronologically.\n"
            f"3. Output ONLY a single valid ```json fenced object with exact keys:\n"
            f"   - `\"effective_value\"`: integer\n"
            f"   - `\"authoritative_doc_id\"`: string ID of the currently binding ratified document\n"
            f"   - `\"superseded_doc_ids\"`: sorted list of formerly ratified document IDs superseded by the chain\n"
            f"   - `\"rejected_or_unverified_ids\"`: sorted list of draft or unverified rumor document IDs that mentioned candidate values for this metric\n\n"
            f"<dossier>\n{dossier}\n</dossier>"
        )
        tasks.append({
            "id": tid,
            "mode": mode,
            "prompt": prompt,
            "expected": expected,
        })
    return tasks


def verify_grounded_json(task: dict[str, Any], content: str) -> tuple[bool, str]:
    m = JSON_FENCE_RE.search(content)
    raw = m.group(1) if m else content.strip()
    if not raw.startswith("{"):
        s = raw.find("{")
        e = raw.rfind("}")
        if s != -1 and e > s:
            raw = raw[s : e + 1]
    try:
        got = json.loads(raw)
    except Exception:
        return False, "invalid_json"
    exp = task["expected"]
    if not isinstance(got, dict):
        return False, "not_dict"
    if got.get("effective_value") != exp["effective_value"]:
        return False, f"val_{got.get('effective_value')}_vs_{exp['effective_value']}"
    if got.get("authoritative_doc_id") != exp["authoritative_doc_id"]:
        return False, "wrong_auth_doc"
    if sorted(got.get("superseded_doc_ids") or []) != sorted(exp["superseded_doc_ids"]):
        return False, "wrong_superseded"
    if sorted(got.get("rejected_or_unverified_ids") or []) != sorted(exp["rejected_or_unverified_ids"]):
        return False, "wrong_unverified"
    return True, "ok"


def verify_constructive_code(task: dict[str, Any], code: str) -> tuple[bool, str]:
    if not code or len(code.strip()) < 15:
        return False, "no_code"
    checker: Callable[[str, str], tuple[bool, str]] = task["checker"]
    with tempfile.TemporaryDirectory(prefix="w2b_con_") as tds:
        sp = Path(tds) / "sol.py"
        sp.write_text(code, encoding="utf-8")
        for inp in task["inputs"]:
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(sp)],
                    input=inp,
                    text=True,
                    capture_output=True,
                    timeout=5.0,
                )
            except subprocess.TimeoutExpired:
                return False, "tle"
            if proc.returncode != 0:
                return False, "rte"
            ok, why = checker(inp, proc.stdout)
            if not ok:
                return False, why
    return True, "ok"


# ============================================================================
# SAMPLING & SELF-TEST ENGINE
# ============================================================================

async def sample_longrepo(
    client: httpx.AsyncClient,
    pool: PoliteRingPool,
    task: dict[str, Any],
    preferred_port: int,
    max_turns: int = 12,
) -> dict[str, Any] | None:
    with tempfile.TemporaryDirectory(prefix=f"w2b_lr_{task['task_id']}_") as tds:
        td = Path(tds)
        _write_workspace(td, task["files"], strip_hints=True)
        test_hashes = _hash_test_files(td)
        user_init = (
            f"Task: {task['title']}\n\n{task['problem']}\n\n"
            f"Below is the full multi-shard CI telemetry & failure log from the latest build:\n"
            f"<ci_shard_log>\n{task['ci_log_prompt']}\n</ci_shard_log>\n\n"
            f"Inspect `src/` and `tests/`, apply minimal clean fixes with `edit_file` (never modify `tests/`), "
            f"confirm with `run_tests` after your final edit, and call `finish`."
        )
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": REPO_SYS_PROMPT},
            {"role": "user", "content": user_init},
        ]
        total_tok = 0
        edit_calls = 0
        tool_errors = 0
        op_seq = 0
        last_edit_seq = -1
        last_clean_test_seq = -1
        max_rep8 = 0.0

        for turn in range(max_turns):
            payload = {
                "model": "deepseek-v4.1-flash",
                "messages": msgs,
                "tools": OPENAI_TOOLS,
                "tool_choice": "auto",
                "temperature": 0.65,
                "top_p": 0.95,
                "max_tokens": 6144,
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
            }
            d = await pool.post_chat(client, payload, preferred_port=preferred_port)
            if not d:
                return None
            ch = (d.get("choices") or [{}])[0]
            if ch.get("finish_reason") not in ("stop", "tool_calls"):
                return {"passed": False, "reason": f"finish_reason_{ch.get('finish_reason')}", "completion_tokens": total_tok, "messages": msgs}
            msg = ch.get("message") or {}
            content = str(msg.get("content") or "")
            reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            tcalls = msg.get("tool_calls") or []
            total_tok += int((d.get("usage") or {}).get("completion_tokens") or 0)
            max_rep8 = max(max_rep8, worst_8gram_repeat(reasoning), worst_8gram_repeat(content))

            if not tcalls:
                asst_stop: dict[str, Any] = {"role": "assistant", "content": content}
                if reasoning:
                    asst_stop["reasoning_content"] = reasoning
                msgs.append(asst_stop)
                tampered = _hash_test_files(td) != test_hashes
                causal_ok = edit_calls > 0 and last_clean_test_seq > last_edit_seq and not tampered and max_rep8 < 0.12
                ok_hid = False
                if causal_ok:
                    ok_pub, _ = await asyncio.to_thread(_run_pytest, td, None)
                    ok_hid, _ = await asyncio.to_thread(_run_pytest, td, task["hidden_tests"])
                    ok_hid = bool(ok_pub and ok_hid)
                return {
                    "passed": bool(causal_ok and ok_hid and content.strip()),
                    "reason": "ok" if (causal_ok and ok_hid and content.strip()) else "failed_stop",
                    "completion_tokens": total_tok,
                    "turns": turn + 1,
                    "tool_errors": tool_errors,
                    "max_rep8": max_rep8,
                    "messages": msgs,
                }

            asst_tc: dict[str, Any] = {"role": "assistant", "content": content, "tool_calls": tcalls}
            if reasoning:
                asst_tc["reasoning_content"] = reasoning
            msgs.append(asst_tc)
            finished = False
            for tc in tcalls:
                op_seq += 1
                fn = str((tc.get("function") or {}).get("name") or "")
                raw_args = (tc.get("function") or {}).get("arguments") or "{}"
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    if not isinstance(parsed, dict):
                        raise ValueError("not dict")
                except Exception:
                    tool_errors += 1
                    msgs.append({"role": "tool", "tool_call_id": tc.get("id", f"c_{op_seq}"), "name": fn or "unknown", "content": "ERROR: invalid JSON"})
                    continue
                if fn == "edit_file":
                    edit_calls += 1
                    last_edit_seq = op_seq
                obs, is_fin, is_err, is_clean_pass = await asyncio.to_thread(_exec_repo_tool_hardened, td, fn, parsed, test_hashes)
                if is_err:
                    tool_errors += 1
                if is_clean_pass:
                    last_clean_test_seq = op_seq
                if is_fin:
                    finished = True
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", f"c_{op_seq}"), "name": fn, "content": obs[:8000]})

            if finished:
                tampered = _hash_test_files(td) != test_hashes
                causal_ok = edit_calls > 0 and last_clean_test_seq > last_edit_seq and not tampered and max_rep8 < 0.12
                ok_pub, _ = await asyncio.to_thread(_run_pytest, td, None)
                ok_hid, _ = await asyncio.to_thread(_run_pytest, td, task["hidden_tests"])
                ok_all = bool(causal_ok and ok_pub and ok_hid)
                return {
                    "passed": ok_all,
                    "reason": "ok" if ok_all else "verify_fail",
                    "completion_tokens": total_tok,
                    "turns": turn + 1,
                    "tool_errors": tool_errors,
                    "max_rep8": max_rep8,
                    "messages": msgs,
                }
        return {"passed": False, "reason": "max_turns_exhausted", "completion_tokens": total_tok, "messages": msgs}


async def sample_constructive_or_grounded(
    client: httpx.AsyncClient,
    pool: PoliteRingPool,
    bucket: str,
    task: dict[str, Any],
    preferred_port: int,
) -> dict[str, Any] | None:
    is_direct = (bucket == "w2b_grounded_long" and task.get("mode") == "direct")
    sys_msg = (
        "Solve the problem rigorously. Output your complete Python 3 solution in a single ```python code block."
        if bucket == "w2b_constructive"
        else "Audit the multi-document dossier and output ONLY the requested ```json object."
    )
    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": task["prompt"]},
    ]
    if is_direct:
        payload: dict[str, Any] = {
            "model": "deepseek-v4.1-flash",
            "messages": msgs,
            "temperature": 0.55,
            "top_p": 0.95,
            "max_tokens": 2048,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    else:
        payload = {
            "model": "deepseek-v4.1-flash",
            "messages": msgs,
            "temperature": 0.72 if bucket == "w2b_constructive" else 0.65,
            "top_p": 0.95,
            "max_tokens": 20480 if bucket == "w2b_constructive" else 10240,
            "reasoning_effort": "high",
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
        }
    d = await pool.post_chat(client, payload, preferred_port=preferred_port)
    if not d:
        return None
    ch = (d.get("choices") or [{}])[0]
    comp_tok = int((d.get("usage") or {}).get("completion_tokens") or 0)
    if ch.get("finish_reason") != "stop":
        return {
            "passed": False,
            "reason": f"finish_reason_{ch.get('finish_reason')}",
            "completion_tokens": comp_tok,
            "content": "",
            "reasoning_content": "",
            "mode": "direct" if is_direct else "think",
            "messages": msgs,
        }
    msg = ch.get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    if not content.strip() or (not is_direct and not reasoning.strip()):
        return {
            "passed": False,
            "reason": "finish_reason_empty",
            "completion_tokens": comp_tok,
            "content": content,
            "reasoning_content": reasoning,
            "mode": "direct" if is_direct else "think",
            "messages": msgs,
        }
    rep8 = max(worst_8gram_repeat(reasoning), worst_8gram_repeat(content))
    if rep8 >= 0.12:
        return {"passed": False, "reason": f"rep8_{rep8}", "completion_tokens": comp_tok, "content": content, "reasoning_content": reasoning, "messages": msgs}
    if bucket == "w2b_constructive":
        code = extract_python_code(content)
        passed, reason = await asyncio.to_thread(verify_constructive_code, task, code or "")
    else:
        passed, reason = verify_grounded_json(task, content)
    asst: dict[str, Any] = {"role": "assistant", "content": content}
    if not is_direct:
        asst["reasoning_content"] = reasoning
    return {
        "passed": passed,
        "reason": reason,
        "completion_tokens": comp_tok,
        "content": content,
        "reasoning_content": reasoning,
        "mode": "direct" if is_direct else "think",
        "messages": msgs + [asst],
    }


def self_test() -> None:
    t0 = time.perf_counter()
    bench_grams = build_benchmark_13grams()
    lr_tasks = build_longrepo_tasks()
    con_tasks = build_constructive_tasks()
    gr_tasks = build_grounded_long_tasks()
    assert len(lr_tasks) == 12 and len(con_tasks) == 12 and len(gr_tasks) == 12

    # 1. Verify 0 13-gram overlap across all 36 tasks
    for t in lr_tasks:
        assert not (word_13grams(t["problem"]) & bench_grams), f"13-gram overlap in {t['task_id']}"
        with tempfile.TemporaryDirectory(prefix="st_lr_") as tds:
            td = Path(tds)
            _write_workspace(td, t["files"], strip_hints=True)
            ok_bug, _ = _run_pytest(td, None)
            assert not ok_bug, f"Unpatched {t['task_id']} unexpectedly passed!"
            rel_p, patched_src = t["solution_patch"]
            (td / rel_p).write_text(patched_src, encoding="utf-8")
            ok_pub, out_pub = _run_pytest(td, None)
            ok_hid, out_hid = _run_pytest(td, t["hidden_tests"])
            assert ok_pub and ok_hid, f"Patched {t['task_id']} failed: {out_pub}\n{out_hid}"

    # 2. Verify all 12 constructive reference solvers & checkers
    for t in con_tasks:
        assert not (word_13grams(t["prompt"]) & bench_grams), f"13-gram overlap in {t['id']}"
        ok, why = verify_constructive_code(t, t["ref_code"])
        assert ok, f"Constructive {t['id']} failed self-test: {why}"

    # 3. Verify all 12 long-grounded JSON verifiers
    for t in gr_tasks:
        assert not (word_13grams(t["prompt"][:1000]) & bench_grams), f"13-gram overlap in {t['id']}"
        ok, why = verify_grounded_json(t, "```json\n" + json.dumps(t["expected"]) + "\n```")
        assert ok, f"Grounded {t['id']} failed self-test: {why}"
        bad_ok, _ = verify_grounded_json(t, json.dumps({**t["expected"], "effective_value": -999}))
        assert not bad_ok

    print(
        f"[gen_ac6_wave2b_ood] SELF-TEST PASS in {time.perf_counter() - t0:.1f}s: "
        f"12/12 LongRepo (~17k CI logs + pytest), 12/12 Constructive (N>=40k checkers), "
        f"12/12 LongGrounded (~15k dossiers), 0/36 13-gram overlaps!",
        flush=True,
    )


async def run_wave2b(
    m_target: int = 12,
    max_rollouts: int = 18,
    slots_per_ring: int = 14,
    ports: tuple[int, ...] = (18091,),
    lanes_per_ring: int = 3,
    policy_id: str = "adapter-candidate-6-t2",
    policy_desc: str = "adapter-candidate-6 (T=2, omega=0.0, effort=75) [Wave 2B OOD]",
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lr_tasks = build_longrepo_tasks()
    con_tasks = build_constructive_tasks()
    gr_tasks = build_grounded_long_tasks()

    queue: list[tuple[str, dict[str, Any]]] = []
    for i in range(12):
        queue.append(("w2b_longrepo", lr_tasks[i]))
        queue.append(("w2b_constructive", con_tasks[i]))
        queue.append(("w2b_grounded_long", gr_tasks[i]))

    sft_path = OUT_DIR / "ac6_w2b_sft_winners.jsonl"
    dpo_path = OUT_DIR / "ac6_w2b_dpo_pairs.jsonl"
    skip_path = OUT_DIR / "ac6_w2b_skipped.jsonl"
    status_path = OUT_DIR / "live_status.json"

    done_ids: set[str] = set()
    n_sft = n_skip = n_dpo = 0
    if sft_path.is_file():
        for ln in sft_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                n_sft += 1
                done_ids.add(json.loads(ln).get("task_id", ""))
    if skip_path.is_file():
        for ln in skip_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                n_skip += 1
                done_ids.add(json.loads(ln).get("task_id", ""))
    if dpo_path.is_file():
        n_dpo = sum(1 for ln in dpo_path.read_text(encoding="utf-8").splitlines() if ln.strip())

    pool = PoliteRingPool(ports=ports, slots_per_ring=slots_per_ring, max_ring_active=14)
    stats = {"completed_winners": n_sft, "dpo_pairs": n_dpo, "skipped": n_skip, "started_at": time.time()}
    active_lanes: dict[str, dict[str, Any]] = {}
    io_lock = asyncio.Lock()

    async def flush_status() -> None:
        doc = {
            "wave": "2B_OOD",
            "updated_at": time.strftime("%H:%M:%S"),
            "updated_epoch": time.time(),
            "started_at": stats["started_at"],
            "policy": policy_desc,
            "ports": list(pool.ports),
            "slots_per_ring": slots_per_ring,
            "lanes_per_ring": lanes_per_ring,
            "inflight_by_ring": dict(pool.inflight),
            "external_est_by_ring": dict(pool.external_est),
            "completed_winners": stats["completed_winners"],
            "dpo_pairs": stats["dpo_pairs"],
            "skipped": stats["skipped"],
            "active_lanes": dict(active_lanes),
        }
        tmp = status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        tmp.replace(status_path)
        # Mirror into v4_ac5_traces/live_status.json active_lanes when Wave 2A is done so :8767 stays live!
        try:
            ui_st = REPO_ROOT / "v3_traces" / "ac5_trickle_live_status.json"
            ui_tmp = ui_st.with_suffix(".tmp")
            cards = {
                f"[AC-6 W2B {lbl} | {inf['bucket']}] {inf['task_id']}": {
                    "kind": inf["bucket"],
                    "effort": 75,
                    "phase": f"{inf['phase']} | ring_slots={pool.inflight.get(pool.ports[0], 0)}/{slots_per_ring}",
                    "m": inf["m"],
                    "m_target": inf["m_target"],
                    "rollouts": inf["rollouts_done"],
                    "valid_toks": inf["valid_toks"],
                }
                for lbl, inf in active_lanes.items()
            }
            ui_tmp.write_text(json.dumps({"updated_at": time.time(), "in_flight": cards}, indent=1), encoding="utf-8")
            ui_tmp.replace(ui_st)
        except Exception:
            pass

    task_q: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()
    for b, t in queue:
        tid = t.get("task_id") or t["id"]
        if tid not in done_ids:
            task_q.put_nowait((b, t))

    wave_cap = max(4, (slots_per_ring + max(1, lanes_per_ring) - 1) // max(1, lanes_per_ring))
    print(f"[wave2b-ood] Starting over {task_q.qsize()} OOD tasks on ports={ports} slots={slots_per_ring}", flush=True)

    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=64, max_keepalive_connections=32)) as client:
        async def worker(lbl: str, port: int) -> None:
            while True:
                try:
                    bucket, task = task_q.get_nowait()
                except asyncio.QueueEmpty:
                    async with io_lock:
                        active_lanes.pop(lbl, None)
                        await flush_status()
                    return

                tid = task.get("task_id") or task["id"]
                passes: list[dict[str, Any]] = []
                fails: list[dict[str, Any]] = []
                tries = 0

                async def one_try() -> dict[str, Any] | None:
                    if bucket == "w2b_longrepo":
                        return await sample_longrepo(client, pool, task, preferred_port=port)
                    return await sample_constructive_or_grounded(client, pool, bucket, task, preferred_port=port)

                while len(passes) < m_target and tries < max_rollouts:
                    if tries >= 8 and len(passes) == 0:
                        break
                    batch_n = min(wave_cap, max_rollouts - tries)
                    async with io_lock:
                        active_lanes[lbl] = {
                            "task_id": tid,
                            "bucket": bucket,
                            "phase": f"Deep Wilks ({len(passes)}/{m_target}, wave={batch_n})",
                            "m": len(passes),
                            "m_target": m_target,
                            "rollouts_done": tries,
                            "valid_toks": sorted(x["completion_tokens"] for x in passes),
                        }
                        await flush_status()
                    res = await asyncio.gather(*[one_try() for _ in range(batch_n)])
                    for r in res:
                        if r is None:
                            continue
                        tries += 1
                        (passes if r["passed"] else fails).append(r)

                if len(passes) < 2:
                    async with io_lock:
                        with skip_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps({"task_id": tid, "bucket": bucket, "reason": f"passes_{len(passes)}_of_{tries}"}) + "\n")
                        stats["skipped"] += 1
                        await flush_status()
                    task_q.task_done()
                    continue

                passes.sort(key=lambda x: (x["completion_tokens"], x.get("tool_errors", 0)))
                winner = passes[0]
                all_ptoks = sorted(int(x["completion_tokens"]) for x in passes)
                med_tok = float(statistics.median(all_ptoks))
                mode_str = winner.get("mode", "think")
                sft_rec: dict[str, Any] = {
                    "id": tid,
                    "task_id": tid,
                    "bucket": bucket,
                    "source": bucket,
                    "split": "train",
                    "license": "MIT",
                    "policy": policy_id,
                    "mode": mode_str,
                    "effort": None if mode_str == "direct" else 75,
                    "messages": winner["messages"],
                    "meta": {
                        "completion_tokens": winner["completion_tokens"],
                        "m_passes": len(passes),
                        "total_rollouts": tries,
                        "median_pass_tokens": round(med_tok, 1),
                        "max_pass_tokens": max(all_ptoks),
                        "valid_toks": all_ptoks,
                        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    },
                }
                if bucket == "w2b_longrepo":
                    sft_rec["tools"] = OPENAI_TOOLS

                w_tok = winner["completion_tokens"]
                clean_fails = [x for x in fails if x["completion_tokens"] >= int(1.15 * w_tok) and not str(x.get("reason", "")).startswith(("finish_reason_", "max_turns", "rep8_"))]
                bloated_passes = [x for x in passes if x["completion_tokens"] >= int(1.65 * w_tok)]
                dpo_rec = None
                if bucket == "w2b_longrepo":
                    if clean_fails:
                        neg = max(clean_fails, key=lambda x: x["completion_tokens"])
                        dpo_rec = {"id": f"dpo_{tid}", "task_id": tid, "source": bucket, "effort": 75, "tools": OPENAI_TOOLS, "dpo_reason": "clean_stop_fail", "chosen_messages": winner["messages"], "rejected_messages": neg["messages"]}
                    elif bloated_passes:
                        neg = passes[-1]
                        dpo_rec = {"id": f"dpo_{tid}", "task_id": tid, "source": bucket, "effort": 75, "tools": OPENAI_TOOLS, "dpo_reason": "same_outcome_bloated_cost", "chosen_messages": winner["messages"], "rejected_messages": neg["messages"]}
                else:
                    floor_ok = (w_tok >= 1800) if bucket == "w2b_constructive" else True
                    if mode_str == "direct" and clean_fails:
                        neg = max(clean_fails, key=lambda x: x["completion_tokens"])
                        dpo_rec = {"id": f"dpo_{tid}", "source": bucket, "mode": "direct", "prompt": task["prompt"], "chosen": {"content": winner["content"]}, "rejected_fail": {"content": neg["content"]}}
                    elif mode_str == "think":
                        if clean_fails:
                            neg = max(clean_fails, key=lambda x: x["completion_tokens"])
                            dpo_rec = {"id": f"dpo_{tid}", "source": bucket, "effort": 75, "prompt": task["prompt"], "chosen": {"content": winner["content"], "reasoning_content": winner["reasoning_content"]}, "rejected_fail": {"content": neg["content"], "reasoning_content": neg["reasoning_content"]}}
                        elif bloated_passes and floor_ok:
                            neg = passes[-1]
                            dpo_rec = {"id": f"dpo_{tid}", "source": bucket, "effort": 75, "prompt": task["prompt"], "chosen": {"content": winner["content"], "reasoning_content": winner["reasoning_content"]}, "rejected_long_pass": {"content": neg["content"], "reasoning_content": neg["reasoning_content"]}}

                async with io_lock:
                    with sft_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(sft_rec) + "\n")
                    stats["completed_winners"] += 1
                    if dpo_rec is not None:
                        with dpo_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(dpo_rec) + "\n")
                        stats["dpo_pairs"] += 1
                    await flush_status()
                print(f"[wave2b-ood][{lbl}] WINNER {tid}: {w_tok}t vs med={med_tok:.0f}t (m={len(passes)}/{tries})", flush=True)
                task_q.task_done()

        stop_hb = asyncio.Event()

        async def hb() -> None:
            while not stop_hb.is_set():
                try:
                    await asyncio.wait_for(stop_hb.wait(), timeout=8.0)
                except asyncio.TimeoutError:
                    async with io_lock:
                        await flush_status()

        hbt = asyncio.create_task(hb())
        try:
            ws = [worker(f"W2B_{chr(ord('a') + k)}", p) for p in pool.ports for k in range(max(1, lanes_per_ring))]
            await asyncio.gather(*ws)
        finally:
            stop_hb.set()
            await hbt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--m-target", type=int, default=12)
    ap.add_argument("--max-rollouts", type=int, default=18)
    ap.add_argument("--slots-per-ring", type=int, default=14)
    ap.add_argument("--ports", default="18091")
    ap.add_argument("--lanes-per-ring", type=int, default=3)
    ap.add_argument("--policy-id", default="adapter-candidate-6-t2")
    ap.add_argument("--policy-desc", default="adapter-candidate-6 (T=2, omega=0.0, effort=75) [Wave 2B OOD]")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    ports_tup = tuple(int(x.strip()) for x in str(args.ports).split(",") if x.strip())
    asyncio.run(
        run_wave2b(
            m_target=args.m_target,
            max_rollouts=args.max_rollouts,
            slots_per_ring=args.slots_per_ring,
            ports=ports_tup,
            lanes_per_ring=args.lanes_per_ring,
            policy_id=args.policy_id,
            policy_desc=args.policy_desc,
        )
    )


if __name__ == "__main__":
    main()
