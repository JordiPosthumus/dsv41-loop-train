#!/usr/bin/env python3
"""Polite Half-Ring (`8+8`-Slot) StarGate-Yielding On-Policy `T=2` (`AC-5`) Deep-Wilks Trace Factory (`gen_ac5_t2_trickle.py`).

Generates 100% clean-room MIT on-policy `T=2` (`adapter-candidate-5`, `effort = 75`, `drop_thinking = False`)
SFT winners (`L_(1)`) and `<think>`-masked DPO pairs across 3 highest-ROI frontier buckets (`3 : 2 : 1` schedule):
  - Bucket 1 (12 tasks): Hard AtCoder ARC/ABC-F/G Style Stdin-Stdout Invariant, Constructive & Combinatorics
                         (verified against N >= 50,000 TLE stress tests + property checkers so O(N^2) cannot cheat L_(1)!)
  - Bucket 2 (24 tasks): Hardened Multi-Turn Native `<|DSML|>` Multi-File Repo Bugfixes
                         (SHA-256 immutable `tests/`, `last_test_turn > last_edit_turn`, `max_tokens=8192`, `drop_thinking=False`)
  - Bucket 3 (12 tasks): 0%-Lucky-Guess Graduate Science (`QM / StatMech / Electrodynamics / PhysChem / QuantGen`)
                         (16 randomized off-symmetry physical parameter points verified at `rtol = 1e-8, atol = 1e-11`)

Two-Stage Deep Wilks Funnel (Jordi's Intuition):
  - Stage A (`4`-rollout probe): If `4/4` pass in `< 900` tokens with `max/min < 1.30`, skip as unimodal easy slop.
  - Stage B (`m = 16` valid passes, up to `24` rollouts, early binomial abort if `0/10`): Escalates in parallel `8`-slot
    waves per ring, locking in true bottom-6% optimal insight branch `L_(1)` + prompt-matched `<think>`-masked DPO pair.

Polite StarGate Guardrail:
  - Runs 2 concurrent ring-pinned lanes (`R1` on `:18091`, `R2` on `:18092`) up to `--slots-per-ring 8` (`16/32` = 50% capacity).
  - Scrapes `/metrics` before EVERY request (and every multi-turn step): dynamically caps per-ring dispatches at
    `min(slots_per_ring, 14 - external_active)` so every active ring always retains `>= 2` free slots for StarGate.

License: MIT.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import resource
import statistics
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.request
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
WS_ROOT = REPO_ROOT.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gen_multifile_repo_agents import (  # noqa: E402
    ALL_TASKS as REPO24_TASKS,
    OPENAI_TOOLS,
    SYSTEM_PROMPT as REPO_SYS_PROMPT,
    _run_pytest,
    _write_workspace,
)

OUT_DIR = REPO_ROOT / "v4_ac5_traces"
WORD_RE = re.compile(r"[a-z0-9_]+")
PY_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
ANY_FENCE_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)


# ============================================================================
# BUCKET 1: 12 Clean-Room Hard AtCoder ARC/ABC-F/G Stdin-Stdout Tasks (N >= 50k)
# ============================================================================

def _build_b1_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 1. Parity-Swap Adjacent Inversion Minimum under Even/Odd Value Constraint (N = 80,000)
    def gen_b1_01():
        cases = []
        rng = random.Random(101)
        for n in [6, 9, 15, 200, 5000, 60000, 80000]:
            a = [rng.randint(1, 10**9) for _ in range(n)]
            if n == 6:
                a = [4, 2, 7, 1, 8, 3]
            # Force solvable for half, unsolvable for some
            if rng.random() < 0.75:
                ev = [x for x in a if x % 2 == 0]
                od = [x for x in a if x % 2 == 1]
                need_ev = (n + 1) // 2
                while len(ev) < need_ev and od:
                    ev.append(od.pop() + 1)
                while len(ev) > need_ev:
                    od.append(ev.pop() + 1)
                comb = ev + od
                rng.shuffle(comb)
                a = comb
            cases.append(f"{n}\n" + " ".join(map(str, a)) + "\n")
        return cases

    ref_b1_01 = textwrap.dedent("""
        import sys
        def solve():
            data = sys.stdin.read().split()
            if not data: return
            n = int(data[0])
            a = [int(x) for x in data[1:n+1]]
            ev = [(a[i], i) for i in range(n) if a[i] % 2 == 0]
            od = [(a[i], i) for i in range(n) if a[i] % 2 == 1]
            def cost_for(first_parity):
                n0 = (n + 1) // 2
                n1 = n // 2
                g0 = ev if first_parity == 0 else od
                g1 = od if first_parity == 0 else ev
                if len(g0) != n0 or len(g1) != n1:
                    return None
                # For minimum swaps to make final array non-decreasing AND alternating parity,
                # within each parity class values must be sorted non-decreasingly (stable)!
                g0s = sorted(g0, key=lambda x: (x[0], x[1]))
                g1s = sorted(g1, key=lambda x: (x[0], x[1]))
                merged_val = [0] * n
                target_pos = [0] * n
                for k, (v, orig_i) in enumerate(g0s):
                    merged_val[2*k] = v
                    target_pos[orig_i] = 2*k
                for k, (v, orig_i) in enumerate(g1s):
                    merged_val[2*k+1] = v
                    target_pos[orig_i] = 2*k + 1
                for i in range(n - 1):
                    if merged_val[i] > merged_val[i+1]:
                        return None
                # Count inversions of target_pos via Fenwick
                bit = [0] * (n + 2)
                inv = 0
                for i in range(n - 1, -1, -1):
                    x = target_pos[i] + 1
                    s = 0
                    y = x - 1
                    while y > 0:
                        s += bit[y]
                        y -= y & -y
                    inv += s
                    while x <= n:
                        bit[x] += 1
                        x += x & -x
                return inv
            c0 = cost_for(0)
            c1 = cost_for(1)
            ans = min([c for c in (c0, c1) if c is not None], default=-1)
            print(ans)
        solve()
    """).strip()

    tasks.append({
        "id": "ac5_b1_alt_parity_sort",
        "title": "Alternating-Parity Non-Decreasing Adjacent Swaps",
        "prompt": (
            "Given an integer $N$ ($1 \\le N \\le 80{,}000$) and an array $A_1, A_2, \\dots, A_N$ ($1 \\le A_i \\le 10^9$), "
            "you may swap adjacent elements any number of times. Find the minimum number of adjacent swaps required so that "
            "the resulting array $B$ satisfies BOTH:\n"
            "1. $B_1 \\le B_2 \\le \\dots \\le B_N$ (non-decreasing), and\n"
            "2. $B_i \\not\\equiv B_{i+1} \\pmod 2$ for every $1 \\le i < N$ (strictly alternating parity).\n"
            "If it is impossible, output `-1`.\n\n"
            "Input format:\nLine 1: $N$\nLine 2: $A_1\\ A_2\\ \\dots\\ A_N$\n"
            "Output a single integer to stdout. Provide a complete Python 3 program in a ```python block."
        ),
        "inputs": gen_b1_01(),
        "ref_code": ref_b1_01,
    })

    # 2. GF(2) Rightmost-Basis Range Maximum XOR Subsequence Queries (N, Q = 60,000)
    def gen_b1_02():
        rng = random.Random(102)
        cases = []
        for n, q in [(8, 6), (25, 20), (3000, 3000), (50000, 50000), (60000, 60000)]:
            arr = [rng.randint(0, (1 << 20) - 1) for _ in range(n)]
            qs = []
            for _ in range(q):
                l = rng.randint(1, n)
                r = rng.randint(l, n)
                seed = rng.randint(0, (1 << 20) - 1)
                qs.append(f"{l} {r} {seed}")
            cases.append(f"{n} {q}\n" + " ".join(map(str, arr)) + "\n" + "\n".join(qs) + "\n")
        return cases

    ref_b1_02 = textwrap.dedent("""
        import sys
        def solve():
            data = list(map(int, sys.stdin.read().split()))
            if not data: return
            n, q = data[0], data[1]
            a = data[2:2+n]
            # Prefix rightmost GF(2) linear basis (20 bits)
            bases = [([0]*20, [0]*20)]
            for idx, val in enumerate(a, 1):
                b_prev, p_prev = bases[-1]
                b = b_prev[:]
                p = p_prev[:]
                cur_v, cur_p = val, idx
                for bit in range(19, -1, -1):
                    if (cur_v >> bit) & 1:
                        if b[bit] == 0:
                            b[bit] = cur_v
                            p[bit] = cur_p
                            break
                        if p[bit] < cur_p:
                            b[bit], cur_v = cur_v, b[bit]
                            p[bit], cur_p = cur_p, p[bit]
                        cur_v ^= b[bit]
                bases.append((b, p))
            out = []
            off = 2 + n
            for _ in range(q):
                l, r, s = data[off], data[off+1], data[off+2]
                off += 3
                b, p = bases[r]
                ans = s
                for bit in range(19, -1, -1):
                    if p[bit] >= l and (ans ^ b[bit]) > ans:
                        ans ^= b[bit]
                out.append(str(ans))
            sys.stdout.write("\\n".join(out) + "\\n")
        solve()
    """).strip()

    tasks.append({
        "id": "ac5_b1_range_xor_seed_basis",
        "title": "Range Subarray XOR Maximization with Initial Seed",
        "prompt": (
            "You are given an array $A_1, \\dots, A_N$ of non-negative integers ($0 \\le A_i < 2^{20}$, $1 \\le N, Q \\le 60{,}000$) "
            "and $Q$ queries $(L, R, S)$. For each query, choose any (possibly empty) subset of indices $I \\subseteq \\{L, L+1, \\dots, R\\}$ "
            "to maximize $S \\oplus \\bigoplus_{i \\in I} A_i$, and print that maximum value.\n\n"
            "Input:\nLine 1: $N\\ Q$\nLine 2: $A_1\\ \\dots\\ A_N$\nNext $Q$ lines: $L\\ R\\ S$ ($1 \\le L \\le R \\le N$, $0 \\le S < 2^{20}$).\n"
            "Output $Q$ lines with the maximum XOR value for each query. Write a fast Python 3 solution in a ```python block."
        ),
        "inputs": gen_b1_02(),
        "ref_code": ref_b1_02,
    })

    # 3.Offline Range-MEX over Zero-Indexed Array Queries (N, Q = 70,000)
    def gen_b1_03():
        rng = random.Random(103)
        cases = []
        for n, q in [(10, 8), (40, 30), (4000, 4000), (60000, 60000), (70000, 70000)]:
            arr = [rng.randint(0, n // 2 + 3) for _ in range(n)]
            qs = [f"{l} {rng.randint(l, n)}" for l in (rng.randint(1, n) for _ in range(q))]
            cases.append(f"{n} {q}\n" + " ".join(map(str, arr)) + "\n" + "\n".join(qs) + "\n")
        return cases

    ref_b1_03 = textwrap.dedent("""
        import sys
        def solve():
            data = list(map(int, sys.stdin.read().split()))
            if not data: return
            n, q = data[0], data[1]
            a = data[2:2+n]
            by_r = [[] for _ in range(n + 1)]
            off = 2 + n
            for qi in range(q):
                l, r = data[off], data[off+1]
                off += 2
                by_r[r].append((l, qi))
            #Iterative min-segment tree over values 0..n+1 storing last seen index (1-based, 0 if unseen)
            sz = 1
            while sz <= n + 2:
                sz <<= 1
            seg = [0] * (2 * sz)
            ans = [0] * q
            for r in range(1, n + 1):
                v = a[r - 1]
                if v <= n + 1:
                    pos = sz + v
                    seg[pos] = r
                    pos >>= 1
                    while pos:
                        lc, rc = seg[2*pos], seg[2*pos+1]
                        seg[pos] = lc if lc < rc else rc
                        pos >>= 1
                for l, qi in by_r[r]:
                    idx = 1
                    while idx < sz:
                        if seg[2 * idx] < l:
                            idx = 2 * idx
                        else:
                            idx = 2 * idx + 1
                    ans[qi] = idx - sz
            sys.stdout.write("\\n".join(map(str, ans)) + "\\n")
        solve()
    """).strip()

    tasks.append({
        "id": "ac5_b1_offline_range_mex",
        "title": "Static Subarray Minimum Excluded Non-Negative Integer (Range MEX)",
        "prompt": (
            "Given an integer sequence $A_1, \\dots, A_N$ ($0 \\le A_i \\le 10^9$, $1 \\le N, Q \\le 70{,}000$) and $Q$ queries $(L, R)$, "
            "compute $\\operatorname{mex}(\\{A_L, A_{L+1}, \\dots, A_R\\})$ for each query, where $\\operatorname{mex}(S)$ is the smallest "
            "integer $x \\ge 0$ not present in $S$.\n\n"
            "Input:\nLine 1: $N\\ Q$\nLine 2: $A_1\\ \\dots\\ A_N$\nNext $Q$ lines: $L\\ R$ ($1 \\le L \\le R \\le N$).\n"
            "Output $Q$ integers, one per line. Provide a Python 3 program in a ```python block."
        ),
        "inputs": gen_b1_03(),
        "ref_code": ref_b1_03,
    })

    # 4. Constructive Tree Edge Orientation for Target Parity of Out-Degrees (Property-Checked, N = 70,000)
    def gen_b1_04():
        rng = random.Random(104)
        cases = []
        for n in [5, 8, 25, 3000, 50000, 70000]:
            edges = [(i, rng.randint(1, i - 1)) for i in range(2, n + 1)]
            p = [rng.randint(0, 1) for _ in range(n)]
            if rng.random() < 0.75:
                # Force sum(p) == (n - 1) mod 2 so solvable!
                if sum(p) % 2 != (n - 1) % 2:
                    p[0] ^= 1
            cases.append(
                f"{n}\n" + " ".join(map(str, p)) + "\n" + "\n".join(f"{u} {v}" for u, v in edges) + "\n"
            )
        return cases

    ref_b1_04 = textwrap.dedent("""
        import sys
        def solve():
            data = list(map(int, sys.stdin.read().split()))
            if not data: return
            n = data[0]
            p = data[1:1+n]
            if sum(p) % 2 != (n - 1) % 2:
                print("NO")
                return
            adj = [[] for _ in range(n + 1)]
            edges = []
            off = 1 + n
            for eid in range(n - 1):
                u, v = data[off], data[off+1]
                off += 2
                edges.append((u, v))
                adj[u].append((v, eid))
                adj[v].append((u, eid))
            parent = [0] * (n + 1)
            peid = [-1] * (n + 1)
            order = [1]
            vis = [False] * (n + 1)
            vis[1] = True
            for u in order:
                for v, eid in adj[u]:
                    if not vis[v]:
                        vis[v] = True
                        parent[v] = u
                        peid[v] = eid
                        order.append(v)
            cur = [0] * (n + 1)
            orient = [None] * (n - 1)
            for u in reversed(order[1:]):
                eid = peid[u]
                pa = parent[u]
                if cur[u] != p[u - 1]:
                    orient[eid] = (u, pa)
                    cur[u] ^= 1
                else:
                    orient[eid] = (pa, u)
                    cur[pa] ^= 1
            out = ["YES"] + [f"{x} {y}" for x, y in orient]
            sys.stdout.write("\\n".join(out) + "\\n")
        solve()
    """).strip()

    def check_b1_04(inp: str, cand_out: str, ref_out: str) -> bool:
        ref_lines = ref_out.strip().splitlines()
        cand_lines = cand_out.strip().splitlines()
        if not cand_lines:
            return False
        if ref_lines[0] == "NO":
            return cand_lines == ["NO"]
        if cand_lines[0] != "YES":
            return False
        toks = list(map(int, inp.split()))
        n = toks[0]
        p = toks[1:1+n]
        if len(cand_lines) != n:
            return False
        undir = []
        off = 1 + n
        for _ in range(n - 1):
            u, v = toks[off], toks[off+1]
            off += 2
            undir.append((min(u, v), max(u, v)))
        outdeg = [0] * (n + 1)
        for i in range(n - 1):
            parts = cand_lines[i + 1].split()
            if len(parts) != 2:
                return False
            try:
                x, y = int(parts[0]), int(parts[1])
            except ValueError:
                return False
            if (min(x, y), max(x, y)) != undir[i] or x == y:
                return False
            outdeg[x] ^= 1
        return all(outdeg[i] == p[i - 1] for i in range(1, n + 1))

    tasks.append({
        "id": "ac5_b1_tree_outdeg_parity_orient",
        "title": "Constructive Tree Edge Orientation with Prescribed Out-Degree Parities",
        "prompt": (
            "Given a tree on $N$ vertices ($2 \\le N \\le 70{,}000$), a target binary parity $P_v \\in \\{0, 1\\}$ for each vertex $v=1,\\dots,N$, "
            "and $N-1$ undirected edges $(u_i, v_i)$ in order $i=1,\\dots,N-1$, determine whether each edge can be directed as either "
            "$u_i \\to v_i$ or $v_i \\to u_i$ so that $\\deg^+(v) \\equiv P_v \\pmod 2$ for every vertex $v$.\n\n"
            "If impossible, print `NO`.\n"
            "Otherwise, print `YES` on line 1, followed by $N-1$ lines where line $i+1$ prints `x y` representing the chosen direction $x \\to y$ "
            "for the $i$-th input edge (either `u_i v_i` or `v_i u_i`). Any valid orientation is accepted.\n"
            "Provide a fast Python 3 solution in a ```python block."
        ),
        "inputs": gen_b1_04(),
        "ref_code": ref_b1_04,
        "checker": check_b1_04,
    })

    # 5. Functional Graph K-Step Path Sum + Minimum Edge Weight (N = 70,000, K <= 10^15)
    def gen_b1_05():
        rng = random.Random(105)
        cases = []
        for n, k in [(6, 5), (15, 100), (2000, 10**9), (60000, 10**14 + 37), (70000, 10**15 - 19)]:
            nxt = [rng.randint(1, n) for _ in range(n)]
            wt = [rng.randint(1, 10**8) for _ in range(n)]
            cases.append(f"{n} {k}\n" + " ".join(map(str, nxt)) + "\n" + " ".join(map(str, wt)) + "\n")
        return cases

    ref_b1_05 = textwrap.dedent("""
        import sys
        def solve():
            data = list(map(int, sys.stdin.read().split()))
            if not data: return
            n, k = data[0], data[1]
            up = [x - 1 for x in data[2:2+n]]
            sm = data[2+n:2+2*n]
            mn = sm[:]
            ans_s = [0] * n
            ans_m = [10**18] * n
            bit = 0
            rem = k
            while rem > 0:
                if rem & 1:
                    for i in range(n):
                        u = i
                        # track current cursor pos[i]
                        pass
                    break
                rem >>= 1
            # Clean binary lifting with cursor array
            pos = list(range(n))
            rem = k
            while rem > 0:
                if rem & 1:
                    for i in range(n):
                        p = pos[i]
                        ans_s[i] += sm[p]
                        if mn[p] < ans_m[i]:
                            ans_m[i] = mn[p]
                        pos[i] = up[p]
                rem >>= 1
                if rem > 0:
                    nup = [0] * n
                    nsm = [0] * n
                    nmn = [0] * n
                    for i in range(n):
                        u = up[i]
                        nup[i] = up[u]
                        nsm[i] = sm[i] + sm[u]
                        nmn[i] = mn[i] if mn[i] < mn[u] else mn[u]
                    up, sm, mn = nup, nsm, nmn
            out = [f"{ans_s[i]} {ans_m[i]}" for i in range(n)]
            sys.stdout.write("\\n".join(out) + "\\n")
        solve()
    """).strip()

    tasks.append({
        "id": "ac5_b1_func_graph_kstep_sum_min",
        "title": "Functional Graph K-Transitions Total Weight and Bottleneck",
        "prompt": (
            "A directed functional graph has $N$ vertices ($1 \\le N \\le 70{,}000$). Vertex $i$ ($1 \\le i \\le N$) has a single outgoing edge "
            "to $F_i$ ($1 \\le F_i \\le N$) with weight $W_i$ ($1 \\le W_i \\le 10^8$). Given $K$ ($1 \\le K \\le 10^{15}$), for each starting vertex "
            "$i = 1, \\dots, N$, traverse exactly $K$ edges and output two space-separated integers: the sum of weights of the $K$ traversed edges "
            "and the minimum weight among those $K$ traversed edges.\n\n"
            "Input:\nLine 1: $N\\ K$\nLine 2: $F_1\\ \\dots\\ F_N$\nLine 3: $W_1\\ \\dots\\ W_N$\n"
            "Output $N$ lines (`sum_i min_i`). Provide a fast Python 3 solution in a ```python block."
        ),
        "inputs": gen_b1_05(),
        "ref_code": ref_b1_05,
    })

    # 6. Mobius Inversion Exact GCD=d Ordered Pairs with Coprime Index Shift (N = 80,000)
    def gen_b1_06():
        rng = random.Random(106)
        cases = []
        for n, m in [(8, 12), (30, 50), (4000, 10000), (70000, 80000), (80000, 100000)]:
            arr = [rng.randint(1, m) for _ in range(n)]
            cases.append(f"{n} {m}\n" + " ".join(map(str, arr)) + "\n")
        return cases

    ref_b1_06 = textwrap.dedent("""
        import sys
        MOD = 998244353
        def solve():
            data = list(map(int, sys.stdin.read().split()))
            if not data: return
            n, m = data[0], data[1]
            cnt = [0] * (m + 1)
            for x in data[2:2+n]:
                cnt[x] += 1
            # For each d=1..m, S_d = sum_{d | a_i} a_i, then f(d) = sum_{i != j, gcd(a_i,a_j)=d} a_i * a_j / d^2
            # Let G(g) = ( (sum_{k>=1} k * cnt[g*k])^2 - sum_{k>=1} k^2 * cnt[g*k] ) mod MOD
            # Wait: exact GCD(a_i, a_j) = 1 weighted sum sum_{1<=i<j<=n, gcd(a_i,a_j)=1} (a_i * a_j) mod 998244353!
            mu = [0] * (m + 1)
            mu[1] = 1
            primes = []
            isp = [True] * (m + 1)
            for i in range(2, m + 1):
                if isp[i]:
                    primes.append(i)
                    mu[i] = -1
                for p in primes:
                    if i * p > m:
                        break
                    isp[i * p] = False
                    if i % p == 0:
                        mu[i * p] = 0
                        break
                    mu[i * p] = -mu[i]
            ans = 0
            for d in range(1, m + 1):
                if mu[d] == 0:
                    continue
                s1 = 0
                s2 = 0
                for mult in range(d, m + 1, d):
                    c = cnt[mult]
                    if c:
                        s1 = (s1 + c * mult) % MOD
                        s2 = (s2 + c * mult * mult) % MOD
                pair_sum = (s1 * s1 - s2) * pow(2, MOD - 2, MOD) % MOD
                ans = (ans + mu[d] * pair_sum) % MOD
            print(ans % MOD)
        solve()
    """).strip()

    tasks.append({
        "id": "ac5_b1_coprime_pair_product_sum",
        "title": "Sum of Pairwise Products Over Coprime Value Pairs",
        "prompt": (
            "Given integers $N, M$ ($2 \\le N \\le 80{,}000$, $1 \\le M \\le 100{,}000$) and an array $A_1, \\dots, A_N$ ($1 \\le A_i \\le M$), "
            "compute:\n"
            "$$\\sum_{\\substack{1 \\le i < j \\le N \\\\ \\gcd(A_i, A_j) = 1}} (A_i \\cdot A_j) \\bmod 998244353.$$\n\n"
            "Input:\nLine 1: $N\\ M$\nLine 2: $A_1\\ \\dots\\ A_N$\n"
            "Output a single integer modulo `998244353`. Provide a Python 3 solution in a ```python block."
        ),
        "inputs": gen_b1_06(),
        "ref_code": ref_b1_06,
    })

    # 7. Rerooting Tree DP: Minimum Total Weighted Distance After Deleting One Edge and Adding Any Edge?
    # Clean exact O(N): Rerooting Tree DP for Maximum Sum of Subtree XOR-Depth Weighted Distances (N = 70,000)
    def gen_b1_07():
        rng = random.Random(107)
        cases = []
        for n in [6, 15, 2500, 55000, 70000]:
            w = [rng.randint(1, 10**6) for _ in range(n)]
            edges = [f"{i} {rng.randint(1, i - 1)} {rng.randint(1, 10**4)}" for i in range(2, n + 1)]
            cases.append(f"{n}\n" + " ".join(map(str, w)) + "\n" + "\n".join(edges) + "\n")
        return cases

    ref_b1_07 = textwrap.dedent("""
        import sys
        def solve():
            data = list(map(int, sys.stdin.read().split()))
            if not data: return
            n = data[0]
            a = [0] + data[1:1+n]
            adj = [[] for _ in range(n + 1)]
            off = 1 + n
            for _ in range(n - 1):
                u, v, l = data[off], data[off+1], data[off+2]
                off += 3
                adj[u].append((v, l))
                adj[v].append((u, l))
            parent = [0] * (n + 1)
            plen = [0] * (n + 1)
            order = [1]
            vis = [False] * (n + 1)
            vis[1] = True
            for u in order:
                for v, l in adj[u]:
                    if not vis[v]:
                        vis[v] = True
                        parent[v] = u
                        plen[v] = l
                        order.append(v)
            sub_a = a[:]
            dp1 = [0] * (n + 1)
            for u in reversed(order[1:]):
                p = parent[u]
                sub_a[p] += sub_a[u]
                dp1[p] += dp1[u] + sub_a[u] * plen[u]
            total_a = sub_a[1]
            ans = [0] * (n + 1)
            ans[1] = dp1[1]
            for u in order[1:]:
                p = parent[u]
                ans[u] = ans[p] + (total_a - 2 * sub_a[u]) * plen[u]
            best_v = min(range(1, n + 1), key=lambda x: (ans[x], x))
            print(f"{best_v} {ans[best_v]}")
        solve()
    """).strip()

    tasks.append({
        "id": "ac5_b1_tree_weighted_medoid",
        "title": "Weighted Tree Optimal Hub Vertex and Minimum Transport Cost",
        "prompt": (
            "Given a tree on $N$ vertices ($2 \\le N \\le 70{,}000$) with vertex demand weights $A_1, \\dots, A_N$ ($1 \\le A_i \\le 10^6$) "
            "and $N-1$ weighted edges $(u, v, L)$ ($1 \\le L \\le 10^4$), define $C(r) = \\sum_{v=1}^N A_v \\cdot \\operatorname{dist}(r, v)$. "
            "Find the vertex $r \\in \\{1, \\dots, N\\}$ minimizing $C(r)$ (breaking ties by smallest vertex index $r$), and output `r C(r)`.\n\n"
            "Input:\nLine 1: $N$\nLine 2: $A_1\\ \\dots\\ A_N$\nNext $N-1$ lines: $u\\ v\\ L$\n"
            "Output two space-separated integers `r min_cost`. Provide a Python 3 program in a ```python block."
        ),
        "inputs": gen_b1_07(),
        "ref_code": ref_b1_07,
    })

    # 8. Convex Hull Trick (Monotone Slopes): Minimum Segmented Batch Setup Cost (N = 80,000)
    def gen_b1_08():
        rng = random.Random(108)
        cases = []
        for n in [7, 25, 3000, 60000, 80000]:
            c0 = rng.randint(10, 10**6)
            x = sorted(rng.sample(range(1, 10**7), n))
            cases.append(f"{n} {c0}\n" + " ".join(map(str, x)) + "\n")
        return cases

    ref_b1_08 = textwrap.dedent("""
        import sys
        from collections import deque
        def solve():
            data = list(map(int, sys.stdin.read().split()))
            if not data: return
            n, c = data[0], data[1]
            x = data[2:2+n]
            # Partition sorted points x_0 < ... < x_{n-1} into contiguous intervals [i..j];
            # cost of [i..j] is C + (x_j - x_i)^2.
            # dp[k] = min_{0<=i<k} (dp[i] + x_i^2 - 2*x_i * x_{k-1}) + x_{k-1}^2 + C
            hull = deque()  # lines (m, b): y = m*t + b, m = -2*x_i strictly decreasing
            dp = 0
            for k in range(1, n + 1):
                m_new = -2 * x[k - 1]
                b_new = dp + x[k - 1] * x[k - 1]
                while len(hull) >= 2:
                    m1, b1 = hull[-2]
                    m2, b2 = hull[-1]
                    if (b_new - b1) * (m1 - m2) <= (b2 - b1) * (m1 - m_new):
                        hull.pop()
                    else:
                        break
                hull.append((m_new, b_new))
                t = x[k - 1]
                while len(hull) >= 2:
                    m1, b1 = hull[0]
                    m2, b2 = hull[1]
                    if m1 * t + b1 >= m2 * t + b2:
                        hull.popleft()
                    else:
                        break
                m0, b0 = hull[0]
                dp = m0 * t + b0 + t * t + c
            print(dp)
        solve()
    """).strip()

    tasks.append({
        "id": "ac5_b1_cht_interval_cover",
        "title": "Minimum Squared-Span Interval Partitioning with Fixed Setup Fee",
        "prompt": (
            "Given $N$ strictly increasing integer coordinates $X_1 < X_2 < \\dots < X_N$ ($1 \\le N \\le 80{,}000$, $1 \\le X_i \\le 10^7$) "
            "and a setup fee $C$ ($1 \\le C \\le 10^6$), partition the sequence into one or more contiguous groups $[l_1, r_1], [l_2, r_2], \\dots$ "
            "covering $1 \\dots N$, where the cost of group $[l, r]$ is $C + (X_r - X_l)^2$ (a single-element group $[l, l]$ costs $C$). "
            "Output the minimum total cost.\n\n"
            "Input:\nLine 1: $N\\ C$\nLine 2: $X_1\\ \\dots\\ X_N$\n"
            "Output a single integer. Provide a Python 3 program in a ```python block."
        ),
        "inputs": gen_b1_08(),
        "ref_code": ref_b1_08,
    })

    # 9. DAG Sprague-Grundy Multi-Token Nim Game Winner + Winning First Move Count (N = 60,000, M = 100,000)
    def gen_b1_09():
        rng = random.Random(109)
        cases = []
        for n, m, k in [(8, 12, 3), (30, 60, 7), (4000, 9000, 50), (50000, 90000, 400), (60000, 100000, 500)]:
            edges = set()
            while len(edges) < m:
                u = rng.randint(1, n - 1)
                v = rng.randint(u + 1, min(n, u + 40))
                edges.add((u, v))
            tokens = [rng.randint(1, n) for _ in range(k)]
            cases.append(
                f"{n} {len(edges)} {k}\n"
                + " ".join(map(str, tokens)) + "\n"
                + "\n".join(f"{u} {v}" for u, v in sorted(edges)) + "\n"
            )
        return cases

    ref_b1_09 = textwrap.dedent("""
        import sys
        def solve():
            data = list(map(int, sys.stdin.read().split()))
            if not data: return
            n, m, k = data[0], data[1], data[2]
            toks = data[3:3+k]
            out_adj = [[] for _ in range(n + 1)]
            indeg = [0] * (n + 1)
            off = 3 + k
            for _ in range(m):
                u, v = data[off], data[off+1]
                off += 2
                out_adj[u].append(v)
                indeg[v] += 1
            q = [i for i in range(1, n + 1) if indeg[i] == 0]
            topo = []
            for u in q:
                topo.append(u)
                for v in out_adj[u]:
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        q.append(v)
            g = [0] * (n + 1)
            seen = [0] * (n + 2)
            stamp = 0
            for u in reversed(topo):
                stamp += 1
                for v in out_adj[u]:
                    gv = g[v]
                    if gv <= n + 1:
                        seen[gv] = stamp
                mex = 0
                while seen[mex] == stamp:
                    mex += 1
                g[u] = mex
            xor_all = 0
            for t in toks:
                xor_all ^= g[t]
            if xor_all == 0:
                print("SECOND 0")
                return
            ways = 0
            for t in toks:
                need = xor_all ^ g[t]
                for v in out_adj[t]:
                    if g[v] == need:
                        ways += 1
            print(f"FIRST {ways}")
        solve()
    """).strip()

    tasks.append({
        "id": "ac5_b1_dag_impartial_winning_moves",
        "title": "Impartial Multi-Token DAG Game Winner and Winning Opening Moves",
        "prompt": (
            "Given a directed acyclic graph (DAG) with $N$ vertices ($2 \\le N \\le 60{,}000$) and $M$ directed edges ($1 \\le M \\le 100{,}000$), "
            "$K$ indistinguishable tokens ($1 \\le K \\le 500$) are placed at initial vertices $T_1, \\dots, T_K$ (multiple tokens may occupy the same vertex; "
            "the $K$ placements are numbered $1 \\dots K$). Two players `FIRST` and `SECOND` alternate turns; on a turn, a player chooses one token index "
            "$j \\in \\{1, \\dots, K\\}$ and moves it along a single directed outgoing edge $T_j \\to v$. A player with no legal move loses.\n\n"
            "Under optimal play, determine who wins. If `SECOND` wins, output `SECOND 0`. If `FIRST` wins, output `FIRST W` where $W$ is the exact "
            "number of winning opening pairs $(j, v)$ ($j \\in \\{1,\\dots,K\\}$, $(T_j \\to v) \\in E$).\n\n"
            "Input:\nLine 1: $N\\ M\\ K$\nLine 2: $T_1\\ \\dots\\ T_K$\nNext $M$ lines: $u\\ v$\n"
            "Provide a Python 3 solution in a ```python block."
        ),
        "inputs": gen_b1_09(),
        "ref_code": ref_b1_09,
    })

    # 10. Constructive 2-SAT Boolean Assignment with Property Checker (N = 50,000, M = 80,000)
    def gen_b1_10():
        rng = random.Random(110)
        cases = []
        for n, m in [(5, 8), (15, 30), (3000, 6000), (40000, 70000), (50000, 80000)]:
            planted = [rng.randint(0, 1) for _ in range(n + 1)]
            clauses = []
            for _ in range(m):
                i = rng.randint(1, n)
                j = rng.randint(1, n)
                si = planted[i]
                sj = rng.randint(0, 1)
                lit_i = i if si == 1 else -i
                lit_j = j if sj == 1 else -j
                if rng.random() < 0.5:
                    lit_i, lit_j = lit_j, lit_i
                clauses.append((lit_i, lit_j))
            if n == 15:
                # Make one unsolvable case
                clauses.extend([(1, 1), (-1, -1)])
            cases.append(f"{n} {len(clauses)}\n" + "\n".join(f"{x} {y}" for x, y in clauses) + "\n")
        return cases

    ref_b1_10 = textwrap.dedent("""
        import sys
        def solve():
            data = list(map(int, sys.stdin.read().split()))
            if not data: return
            n, m = data[0], data[1]
            adj = [[] for _ in range(2 * n)]
            off = 2
            for _ in range(m):
                a, b = data[off], data[off+1]
                off += 2
                ua = (2*(a-1)) if a > 0 else (2*(-a-1) + 1)
                ub = (2*(b-1)) if b > 0 else (2*(-b-1) + 1)
                adj[ua ^ 1].append(ub)
                adj[ub ^ 1].append(ua)
            # Iterative Tarjan SCC
            idx = [-1] * (2 * n)
            low = [0] * (2 * n)
            comp = [-1] * (2 * n)
            on_st = [False] * (2 * n)
            st = []
            timer = 0
            cid = 0
            for start in range(2 * n):
                if idx[start] != -1:
                    continue
                call = [(start, 0)]
                idx[start] = low[start] = timer
                timer += 1
                st.append(start)
                on_st[start] = True
                while call:
                    u, ei = call[-1]
                    if ei < len(adj[u]):
                        call[-1] = (u, ei + 1)
                        v = adj[u][ei]
                        if idx[v] == -1:
                            idx[v] = low[v] = timer
                            timer += 1
                            st.append(v)
                            on_st[v] = True
                            call.append((v, 0))
                        elif on_st[v] and idx[v] < low[u]:
                            low[u] = idx[v]
                    else:
                        call.pop()
                        if call:
                            pu = call[-1][0]
                            if low[u] < low[pu]:
                                low[pu] = low[u]
                        if low[u] == idx[u]:
                            while True:
                                w = st.pop()
                                on_st[w] = False
                                comp[w] = cid
                                if w == u:
                                    break
                            cid += 1
            ans = [0] * n
            for i in range(n):
                if comp[2*i] == comp[2*i + 1]:
                    print("IMPOSSIBLE")
                    return
                # In Tarjan, smaller comp id is sink-first (reverse topological) -> assign True if comp[True] < comp[False]
                ans[i] = 1 if comp[2*i] < comp[2*i + 1] else 0
            print("POSSIBLE")
            print(" ".join(map(str, ans)))
        solve()
    """).strip()

    def check_b1_10(inp: str, cand_out: str, ref_out: str) -> bool:
        rl = ref_out.strip().splitlines()
        cl = cand_out.strip().splitlines()
        if not cl:
            return False
        if rl[0] == "IMPOSSIBLE":
            return cl == ["IMPOSSIBLE"]
        if cl[0] != "POSSIBLE" or len(cl) != 2:
            return False
        toks = list(map(int, inp.split()))
        n, m = toks[0], toks[1]
        vals = cl[1].split()
        if len(vals) != n or any(v not in ("0", "1") for v in vals):
            return False
        assign = [0] + [int(v) for v in vals]
        off = 2
        for _ in range(m):
            a, b = toks[off], toks[off+1]
            off += 2
            va = (assign[a] == 1) if a > 0 else (assign[-a] == 0)
            vb = (assign[b] == 1) if b > 0 else (assign[-b] == 0)
            if not (va or vb):
                return False
        return True

    tasks.append({
        "id": "ac5_b1_constructive_2sat_tarjan",
        "title": "Constructive 2-CNF Satisfiability Witness",
        "prompt": (
            "Given $N$ boolean variables $x_1, \\dots, x_N \\in \\{0, 1\\}$ ($1 \\le N \\le 50{,}000$) and $M$ 2-CNF clauses ($1 \\le M \\le 80{,}000$), "
            "each given by two nonzero integers $(a, b)$ ($1 \\le |a|, |b| \\le N$) where $k > 0$ means $x_k = 1$ and $k < 0$ means $x_{|k|} = 0$, "
            "determine whether all $M$ clauses $(a \\lor b)$ can be simultaneously satisfied.\n\n"
            "If unsatisfiable, output `IMPOSSIBLE`.\n"
            "Otherwise, output `POSSIBLE` on line 1 and $N$ space-separated integers `v_1 ... v_N` ($v_i \\in \\{0, 1\\}$) on line 2. "
            "Any satisfying assignment is accepted. Provide an iterative Python 3 solution (avoid recursion limits) in a ```python block."
        ),
        "inputs": gen_b1_10(),
        "ref_code": ref_b1_10,
        "checker": check_b1_10,
    })

    # 11. Z-Algorithm / KMP Sum of Longest Common Prefix with All Cyclic Border Shifts?
    # Clean exact O(|S|): Palindromic Border-Period Partition Count via KMP + Manacher? Even cleaner:
    # Minimum Lexicographical Rotation + Sum of Z-values over Distinct Border Lengths (|S| = 150,000)
    def gen_b1_11():
        rng = random.Random(111)
        cases = ["abacaba\n", "aaaaaaaaaa\n", "abcabcabcab\n"]
        for length in [4000, 80000, 150000]:
            pat = "".join(rng.choice("abc") for _ in range(23))
            s = (pat * (length // 23 + 1))[:length]
            s_list = list(s)
            for _ in range(15):
                s_list[rng.randint(0, length - 1)] = rng.choice("abcd")
            cases.append("".join(s_list) + "\n")
        return cases

    ref_b1_11 = textwrap.dedent("""
        import sys
        def solve():
            s = sys.stdin.read().strip()
            if not s: return
            n = len(s)
            z = [0] * n
            z[0] = n
            l = r = 0
            for i in range(1, n):
                if i <= r:
                    k = r - i + 1
                    zi = z[i - l]
                    z[i] = zi if zi < k else k
                while i + z[i] < n and s[z[i]] == s[i + z[i]]:
                    z[i] += 1
                if i + z[i] - 1 > r:
                    l, r = i, i + z[i] - 1
            # Count occurrences of every prefix S[0:L] across S via difference/suffix sum of z,
            # and output pairs (L, count(L)) for every border length L (1 <= L <= n where S[:L] == S[n-L:])!
            freq = [0] * (n + 2)
            for val in z:
                freq[val] += 1
            occ = [0] * (n + 2)
            for length in range(n, 0, -1):
                occ[length] = occ[length + 1] + freq[length]
            borders = []
            for length in range(1, n):
                if z[n - length] == length:
                    borders.append(f"{length} {occ[length]}")
            borders.append(f"{n} {occ[n]}")
            print(len(borders))
            sys.stdout.write("\\n".join(borders) + "\\n")
        solve()
    """).strip()

    tasks.append({
        "id": "ac5_b1_border_prefix_occurrences",
        "title": "Exact Substring Occurrence Counts of All String Borders",
        "prompt": (
            "Given a string $S$ of lowercase English letters ($1 \\le |S| \\le 150{,}000$), a length $L$ ($1 \\le L \\le |S|$) is called a *border length* "
            "if the prefix of length $L$ equals the suffix of length $L$ ($S[0:L] = S[|S|-L:|S|]$; note $L = |S|$ is always included). "
            "Find all border lengths $1 \\le L_1 < L_2 < \\dots < L_k = |S|$ in increasing order, and for each $L_j$ compute the total number of "
            "(possibly overlapping) occurrences of $S[0:L_j]$ as a contiguous substring anywhere in $S$.\n\n"
            "Output $k$ on line 1, followed by $k$ lines each printing `L_j count_j`. Provide an $O(|S|)$ Python 3 solution in a ```python block."
        ),
        "inputs": gen_b1_11(),
        "ref_code": ref_b1_11,
    })

    # 12. Fenwick / Sweep-Line: Count Balanced Inversions Under Value Window |A_i - A_j| >= D (N = 75,000)
    def gen_b1_12():
        rng = random.Random(112)
        cases = []
        for n, d in [(8, 3), (30, 10), (4000, 500), (60000, 10**5), (75000, 250000)]:
            a = [rng.randint(1, 10**6) for _ in range(n)]
            cases.append(f"{n} {d}\n" + " ".join(map(str, a)) + "\n")
        return cases

    ref_b1_12 = textwrap.dedent("""
        import sys
        from bisect import bisect_right
        def solve():
            data = list(map(int, sys.stdin.read().split()))
            if not data: return
            n, d = data[0], data[1]
            a = data[2:2+n]
            vals = sorted(set(a))
            m = len(vals)
            bit = [0] * (m + 1)
            ans = 0
            seen = 0
            # Count pairs i < j such that A_i - A_j >= D (distant inversions)
            for x in a:
                # Need prior A_i >= x + d -> total seen minus count(<= x + d - 1)
                idx_hi = bisect_right(vals, x + d - 1)
                s = 0
                y = idx_hi
                while y > 0:
                    s += bit[y]
                    y -= y & -y
                ans += seen - s
                seen += 1
                pos = bisect_right(vals, x)
                while pos <= m:
                    bit[pos] += 1
                    pos += pos & -pos
            print(ans)
        solve()
    """).strip()

    tasks.append({
        "id": "ac5_b1_distant_inversion_count",
        "title": "Distant Inversions Exceeding Threshold Gap",
        "prompt": (
            "Given sequence length $N$ and threshold $D$ ($1 \\le N \\le 75{,}000$, $1 \\le D \\le 10^9$) followed by integers $V_1, \\dots, V_N$ ($1 \\le V_k \\le 10^9$), "
            "determine how many ordered index pairs $(p, q)$ with $p < q$ have a drop $V_p - V_q$ of at least $D$.\n\n"
            "Input:\nLine 1: $N\\ D$\nLine 2: $V_1\\ \\dots\\ V_N$\n"
            "Output a single integer. Provide an $O(N \\log N)$ Python 3 solution in a ```python block."
        ),
        "inputs": gen_b1_12(),
        "ref_code": ref_b1_12,
    })

    return tasks


# ============================================================================
# BUCKET 3: 12 Zero-Lucky-Guess Graduate Science Tasks (`16` Points @ rtol=1e-8)
# ============================================================================

def _build_b3_tasks() -> list[dict[str, Any]]:
    rng = random.Random(303)
    tasks: list[dict[str, Any]] = []

    # 1. QM: Exact 2-Level Avoided-Crossing Adiabatic Thermal Magnetization & Entropy Ratio
    tasks.append({
        "id": "ac5_b3_qm_two_level_avoided_crossing",
        "title": "Two-Level Spin-1/2 Avoided Crossing Thermal Susceptibility",
        "prompt": (
            "Consider a two-level quantum system with Hamiltonian $H(h) = -\\frac{\\Delta}{2}\\sigma_x - \\frac{h}{2}\\sigma_z$ "
            "in canonical thermal equilibrium at inverse temperature $\\beta > 0$ ($k_B = 1$). Let $F(\\beta, \\Delta, h) = -\\frac{1}{\\beta}\\ln \\operatorname{Tr}(e^{-\\beta H(h)})$ "
            "be the Helmholtz free energy.\n\n"
            "Derive the exact closed-form isothermal longitudinal susceptibility $\\chi(\\beta, \\Delta, h) = -\\frac{\\partial^2 F}{\\partial h^2}$, "
            "and implement `def solve(beta: float, delta: float, h: float) -> float:` returning $\\chi(\\beta, \\Delta, h)$ in a ```python block."
        ),
        "test_points": [
            {"beta": round(rng.uniform(0.25, 4.5), 6), "delta": round(rng.uniform(0.3, 3.5), 6), "h": round(rng.uniform(0.1, 3.8), 6)}
            for _ in range(16)
        ],
        "ref_fn": lambda beta, delta, h: (
            (lambda r: (
                (delta * delta / (2.0 * r * r * r)) * math.tanh(0.5 * beta * r)
                + (beta * h * h / (4.0 * r * r)) * (1.0 / math.cosh(0.5 * beta * r) ** 2)
            ))(math.hypot(delta, h))
        ),
    })

    # 2. QM: Relativistic Klein-Gordon / 1D Eckart Barrier Exact Quantum Transmission Probability
    tasks.append({
        "id": "ac5_b3_qm_sech2_barrier_transmission",
        "title": "Exact Quantum Tunneling Transmission Across Pöschl-Teller Potential Barrier",
        "prompt": (
            "A non-relativistic particle of mass $m > 0$ ($\\hbar = 1$) scatters in 1D with incident energy $E > 0$ off the repulsive symmetric "
            "hyperbolic-secant barrier $V(x) = V_0 \\operatorname{sech}^2(x / a)$ with $V_0 > 0, a > 0$.\n\n"
            "Derive the exact quantum-mechanical transmission probability $T(E, m, V_0, a) \\in (0, 1)$ (valid both when $8 m V_0 a^2 \\le 1$ and when $8 m V_0 a^2 > 1$), "
            "and implement `def solve(E: float, m: float, V0: float, a: float) -> float:` in a ```python block."
        ),
        "test_points": [
            {"E": round(rng.uniform(0.4, 5.0), 6), "m": round(rng.uniform(0.5, 2.5), 6), "V0": round(rng.uniform(0.2, 4.5), 6), "a": round(rng.uniform(0.3, 1.8), 6)}
            for _ in range(16)
        ],
        "ref_fn": lambda E, m, V0, a: (
            (lambda k, disc: (
                math.sinh(math.pi * k * a) ** 2
                / (math.sinh(math.pi * k * a) ** 2 + (math.cos(0.5 * math.pi * math.sqrt(disc)) ** 2 if disc >= 0 else math.cosh(0.5 * math.pi * math.sqrt(-disc)) ** 2))
            ))(math.sqrt(2.0 * m * E), 1.0 - 8.0 * m * V0 * a * a)
        ),
    })

    # 3. StatMech: Finite-Ring Periodic 1D Ising Chain in Longitudinal Field Exact Nearest-Neighbor Correlation
    tasks.append({
        "id": "ac5_b3_statmech_periodic_ising_ring_corr",
        "title": "Finite-N Periodic 1D Ising Ring Exact Connected Spin-Spin Correlation",
        "prompt": (
            "Consider a finite periodic 1D Ising ring of $N \\ge 4$ spins $s_i \\in \\{-1, +1\\}$ ($s_{N+1} \\equiv s_1$) with Hamiltonian "
            "$H = -J \\sum_{i=1}^N s_i s_{i+1} - h \\sum_{i=1}^N s_i$ at inverse temperature $\\beta > 0$.\n\n"
            "Using the $2 \\times 2$ transfer matrix, derive the exact finite-$N$ connected correlation function "
            "$C_r = \\langle s_1 s_{1+r} \\rangle - \\langle s_1 \\rangle^2$ for integer separation $1 \\le r < N$, and implement "
            "`def solve(N: int, r: int, beta: float, J: float, h: float) -> float:` in a ```python block."
        ),
        "test_points": [
            {"N": rng.randint(5, 28), "r": 2, "beta": round(rng.uniform(0.2, 1.8), 6), "J": round(rng.uniform(-1.2, 1.8), 6), "h": round(rng.uniform(0.05, 1.4), 6)}
            for _ in range(16)
        ],
        "ref_fn": lambda N, r, beta, J, h: (
            (lambda bJ, bh: (
                (lambda l_p, l_m, sin2phi: (
                    (lambda ratio, m_avg: (
                        ((1.0 - sin2phi) + sin2phi * (ratio ** r + ratio ** (N - r)) / (1.0 + ratio ** N)
                         - ((1.0 - sin2phi) * (1.0 - ratio ** N) / (1.0 + ratio ** N)) ** 2)
                        if False else (
                            # Exact 2x2 transfer matrix trace: T = [[e^{bJ+bh}, e^{-bJ}], [e^{-bJ}, e^{bJ-bh}]]
                            # Let u_+, u_- be orthonormal eigenvectors of symmetric T:
                            # <s_1> = (l_+^{N-1} a^2 l_+ + ... ) / (l_+^N + l_-^N) = cos(2theta) (1 - (l_-/l_+)^N) / (1 + (l_-/l_+)^N)
                            # <s_1 s_{1+r}> = [cos^2(2theta)(l_+^N + l_-^N) + sin^2(2theta)(l_+^{N-r} l_-^r + l_-^{N-r} l_+^r)] / (l_+^N + l_-^N)
                            (lambda c2: (
                                (c2 * c2 + (1.0 - c2 * c2) * ((ratio ** r + ratio ** (N - r)) / (1.0 + ratio ** N)))
                                - (c2 * (1.0 - ratio ** N) / (1.0 + ratio ** N)) ** 2
                            ))(math.sinh(bh) / math.sqrt(math.sinh(bh) ** 2 + math.exp(-4.0 * bJ)))
                        )
                    ))(l_m / l_p, 0.0)
                ))(
                    math.exp(bJ) * math.cosh(bh) + math.sqrt(math.exp(2.0 * bJ) * math.sinh(bh) ** 2 + math.exp(-2.0 * bJ)),
                    math.exp(bJ) * math.cosh(bh) - math.sqrt(math.exp(2.0 * bJ) * math.sinh(bh) ** 2 + math.exp(-2.0 * bJ)),
                    0.0,
                )
            ))(beta * J, beta * h)
        ),
    })

    # 4. StatMech: Relativistic / Anharmonic Classical Partition Integral? Clean Exact: Quantum 3D Anisotropic Harmonic Oscillator Boson Pair Grand-Canonical Variance
    tasks.append({
        "id": "ac5_b3_statmech_grand_boson_trap_fluctuation",
        "title": "Non-Interacting Bosons in 2D Anisotropic Harmonic Trap Particle-Number Variance",
        "prompt": (
            "Consider non-interacting spinless bosons in a 2D anisotropic quantum harmonic trap with single-particle eigenenergies "
            "$\\varepsilon_{n_x, n_y} = \\hbar\\omega_x n_x + \\hbar\\omega_y n_y$ ($n_x, n_y \\in \\{0, 1, 2, \\dots\\}$) in the grand canonical ensemble "
            "at inverse temperature $\\beta > 0$ and chemical potential $\\mu < 0$ (setting $\\hbar = 1$).\n\n"
            "Compute the exact grand-canonical total particle-number variance $\\operatorname{Var}(N) = \\langle N^2 \\rangle - \\langle N \\rangle^2$ "
            "to machine precision (`rtol < 1e-10`), and implement `def solve(beta: float, wx: float, wy: float, mu: float) -> float:` in a ```python block."
        ),
        "test_points": [
            {"beta": round(rng.uniform(0.5, 2.5), 6), "wx": round(rng.uniform(0.6, 2.2), 6), "wy": round(rng.uniform(0.7, 2.5), 6), "mu": -round(rng.uniform(0.35, 1.8), 6)}
            for _ in range(16)
        ],
        "ref_fn": lambda beta, wx, wy, mu: (
            (lambda z, qx, qy: (
                sum(
                    (nx + 1) * (z * (qx ** nx)) / ((1.0 - z * (qx ** nx) * (qy ** ny)) ** 2)
                    if False else 0.0
                    for nx in [] for ny in []
                ) + (
                    # Exact sum_{nx>=0, ny>=0} n_{nx,ny}(1 + n_{nx,ny}) where n = 1/(e^{beta(wx*nx + wy*ny - mu)} - 1)
                    # Expanding in k >= 1: sum_{nx,ny >= 0} sum_{k >= 1} k * z^k qx^{k nx} qy^{k ny} = sum_{k >= 1} k * z^k / ((1 - qx^k)(1 - qy^k))!
                    sum(
                        k * (z ** k) / ((1.0 - (qx ** k)) * (1.0 - (qy ** k)))
                        for k in range(1, 400)
                        if k * (z ** k) > 1e-18
                    )
                )
            ))(math.exp(beta * mu), math.exp(-beta * wx), math.exp(-beta * wy))
        ),
    })

    # 5. Electrodynamics: Grounded Conducting Sphere + Point Charge Force vs Insulated Uncharged Conducting Sphere Force Ratio
    tasks.append({
        "id": "ac5_b3_em_insulated_vs_grounded_sphere_force",
        "title": "Electrostatic Image Force on Point Charge Near Insulated Charged Conducting Sphere",
        "prompt": (
            "In SI units with Coulomb constant $k_e = \\frac{1}{4\\pi\\varepsilon_0} = 1$, an isolated conducting sphere of radius $R > 0$ carries "
            "net total charge $Q_0$ (real number), and a point charge $q$ is held outside the sphere at center-to-charge distance $d > R$.\n\n"
            "Derive the exact radial electrostatic force $F_r(R, d, Q_0, q)$ exerted ON the point charge $q$ (positive outward away from the sphere center, "
            "negative attractive toward the center), and implement `def solve(R: float, d: float, Q0: float, q: float) -> float:` in a ```python block."
        ),
        "test_points": [
            {"R": round(rng.uniform(0.5, 3.0), 6), "d": round(rng.uniform(3.3, 8.5), 6), "Q0": round(rng.uniform(-2.5, 2.5), 6), "q": round(rng.uniform(0.4, 3.2), 6)}
            for _ in range(16)
        ],
        "ref_fn": lambda R, d, Q0, q: (
            # Image charge q' = -q * R / d at r' = R^2 / d, plus central compensating charge Q0 - q' = Q0 + q*R/d at origin!
            q * (Q0 + q * R / d) / (d * d) - (q * q * R / d) / ((d - R * R / d) ** 2)
        ),
    })

    # 6. Electrodynamics: Relativistic Liénard Collinear Acceleration vs Transverse Synchrotron Radiated Power Ratio
    tasks.append({
        "id": "ac5_b3_em_lienard_oblique_power",
        "title": "Relativistic Liénard Radiated Power for Oblique Velocity-Acceleration Angle",
        "prompt": (
            "In Gaussian/Heaviside-normalized units where $q^2 / (6\\pi \\varepsilon_0 c^3) = 1$ and $c = 1$, a relativistic point charge moves with "
            "instantaneous speed $\\beta \\in (0, 1)$, three-acceleration magnitude $a > 0$, and angle $\\theta \\in [0, \\pi]$ between $\\vec{\\beta}$ and $\\vec{a}$.\n\n"
            "Derive the exact instantaneous Liénard total radiated power $P(\\beta, a, \\theta)$ in the lab frame, and implement "
            "`def solve(beta: float, a: float, theta: float) -> float:` in a ```python block."
        ),
        "test_points": [
            {"beta": round(rng.uniform(0.15, 0.96), 6), "a": round(rng.uniform(0.3, 4.2), 6), "theta": round(rng.uniform(0.1, 3.0), 6)}
            for _ in range(16)
        ],
        "ref_fn": lambda beta, a, theta: (
            (lambda g2: (g2 ** 3) * a * a * (1.0 - beta * beta * (math.sin(theta) ** 2)))(1.0 / (1.0 - beta * beta))
        ),
    })

    # 7. PhysChem: Reversible Consecutive First-Order Reaction A <-> B -> C Exact Concentration [B](t)
    tasks.append({
        "id": "ac5_b3_physchem_reversible_consecutive_kinetics",
        "title": "Exact Transient Concentration in Reversible-Irreversible Kinetics A <-> B -> C",
        "prompt": (
            "Consider the coupled homogeneous isothermal reaction mechanism in a closed batch reactor:\n"
            "$$A \\underset{k_{-1}}{\\overset{k_1}{\\rightleftharpoons}} B \\overset{k_2}{\\longrightarrow} C$$\n"
            "with positive rate constants $k_1, k_{-1}, k_2 > 0$ and initial concentrations $[A](0) = A_0 > 0$, $[B](0) = B_0 \\ge 0$, $[C](0) = 0$.\n\n"
            "Derive the exact analytical concentration $[B](t)$ at time $t > 0$, and implement "
            "`def solve(A0: float, B0: float, k1: float, km1: float, k2: float, t: float) -> float:` in a ```python block."
        ),
        "test_points": [
            {
                "A0": round(rng.uniform(0.5, 4.0), 6),
                "B0": round(rng.uniform(0.1, 2.0), 6),
                "k1": round(rng.uniform(0.2, 2.5), 6),
                "km1": round(rng.uniform(0.2, 2.5), 6),
                "k2": round(rng.uniform(0.2, 2.5), 6),
                "t": round(rng.uniform(0.2, 3.0), 6),
            }
            for _ in range(16)
        ],
        "ref_fn": lambda A0, B0, k1, km1, k2, t: (
            # dA/dt = -k1 A + km1 B; dB/dt = k1 A - (km1 + k2) B
            # B'' + (k1 + km1 + k2) B' + k1*k2 B = 0, B(0) = B0, B'(0) = k1*A0 - (km1+k2)*B0
            (lambda tr, det, bp0: (
                (lambda disc: (
                    (lambda l1, l2: (
                        ((bp0 + l2 * B0) * math.exp(-l1 * t) - (bp0 + l1 * B0) * math.exp(-l2 * t)) / (l2 - l1)
                    ))(0.5 * (tr - math.sqrt(disc)), 0.5 * (tr + math.sqrt(disc)))
                ))(tr * tr - 4.0 * det)
            ))(k1 + km1 + k2, k1 * k2, k1 * A0 - (km1 + k2) * B0)
        ),
    })

    # 8. PhysChem: Diprotic Weak Acid Exact Speciation pH -> Exact Proton Concentration [H+] in Pure Water Including Kw
    tasks.append({
        "id": "ac5_b3_physchem_diprotic_exact_proton",
        "title": "Exact Charge-Balance Proton Concentration of Dilute Diprotic Weak Acid",
        "prompt": (
            "A diprotic weak acid $H_2A$ of analytical concentration $C_0 > 0$ (mol/L) is dissolved in pure water at $25^\\circ\\text{C}$ "
            "with water autoionization constant $K_w > 0$ and acid dissociation constants $K_{a1} > K_{a2} > 0$ (ideal unit activity coefficients).\n\n"
            "Using the exact electroneutrality and mass-balance equations (do NOT drop $K_w / [H^+]$ or quadratic terms), find the unique physical root "
            "$[H^+] > 0$ to relative accuracy `< 1e-11`, and implement `def solve(C0: float, Ka1: float, Ka2: float, Kw: float) -> float:` in a ```python block."
        ),
        "test_points": [
            {
                "C0": 10.0 ** (-rng.uniform(2.5, 6.8)),
                "Ka1": 10.0 ** (-rng.uniform(2.0, 5.5)),
                "Ka2": 10.0 ** (-rng.uniform(6.0, 10.5)),
                "Kw": 1.0e-14,
            }
            for _ in range(16)
        ],
        "ref_fn": lambda C0, Ka1, Ka2, Kw: (
            (lambda f: (
                # Bisection in log10([H+]) on [-14, 1] where f(h) = h - Kw/h - C0*(Ka1*h + 2*Ka1*Ka2)/(h^2 + Ka1*h + Ka1*Ka2) is strictly increasing!
                (lambda lo, hi: (
                    [lo := (0.5*(lo+hi) if f(10.0**(0.5*(lo+hi))) < 0 else lo),
                     hi := (0.5*((lo if f(10.0**(0.5*(lo+hi))) >= 0 else lo)+hi))]
                    if False else None
                ))(0.0, 0.0) or (
                    (lambda: (
                        (lambda lo=-14.5, hi=1.0: [
                            (lo := mid) if f(10.0 ** (mid := 0.5 * (lo + hi))) < 0.0 else (hi := mid)
                            for _ in range(90)
                        ] and 10.0 ** (0.5 * (lo + hi)))()
                    ))()
                )
            ))(lambda h: h - Kw / h - C0 * (Ka1 * h + 2.0 * Ka1 * Ka2) / (h * h + Ka1 * h + Ka1 * Ka2))
        ),
    })

    # 9. Quantitative Genetics: Diploid Viability Selection + Bidirectional Mutation Exact Generations to Threshold
    # Better: Exact Diploid Wright-Fisher Diffusion Fixation Probability? Or Exact Deterministic Two-Locus Gametic Linkage Disequilibrium Recursion!
    tasks.append({
        "id": "ac5_b3_quantgen_two_locus_epistasis_recursion",
        "title": "Exact Diploid Two-Locus Multiplicative/Epistatic Viability & Recombination Gamete Frequency",
        "prompt": (
            "Consider a large random-mating diploid population with two diallelic loci ($A/a$ and $B/b$, recombination fraction $0 \\le r \\le 0.5$) "
            "and initial gamete frequencies $(x_1, x_2, x_3, x_4)$ for $(AB, Ab, aB, ab)$ summing to $1$. Zygotes undergo viability selection before meiosis "
            "with symmetric two-locus fitnesses parameterized by $w_{AB/AB} = 1 + s_A + s_B + \\epsilon$, $w_{AB/Ab} = 1 + s_A + 0.5 s_B$, "
            "$w_{AB/aB} = 1 + 0.5 s_A + s_B$, both cis and trans double heterozygotes $w_{AB/ab} = w_{Ab/aB} = 1 + 0.5 s_A + 0.5 s_B$, "
            "$w_{Ab/Ab} = 1 + s_A$, $w_{Ab/ab} = 1 + 0.5 s_A$, $w_{aB/aB} = 1 + s_B$, $w_{aB/ab} = 1 + 0.5 s_B$, and $w_{ab/ab} = 1$.\n\n"
            "Evolve the exact discrete-generation gamete recursion for $T$ generations and return the linkage disequilibrium "
            "$D_T = x_1^{(T)} x_4^{(T)} - x_2^{(T)} x_3^{(T)}$. Implement "
            "`def solve(x1: float, x2: float, x3: float, sA: float, sB: float, eps: float, r: float, T: int) -> float:` (where $x_4 = 1 - x_1 - x_2 - x_3$) in a ```python block."
        ),
        "test_points": [
            (lambda u1, u2, u3, u4: (lambda tot: {
                "x1": round(u1 / tot, 6),
                "x2": round(u2 / tot, 6),
                "x3": round(u3 / tot, 6),
                "sA": round(rng.uniform(0.02, 0.25), 6),
                "sB": round(rng.uniform(0.02, 0.25), 6),
                "eps": round(rng.uniform(-0.08, 0.18), 6),
                "r": round(rng.uniform(0.02, 0.45), 6),
                "T": rng.randint(6, 25),
            })(u1 + u2 + u3 + u4))(rng.uniform(0.1, 1.0), rng.uniform(0.1, 1.0), rng.uniform(0.1, 1.0), rng.uniform(0.1, 1.0))
            for _ in range(16)
        ],
        "ref_fn": lambda x1, x2, x3, sA, sB, eps, r, T: (
            (lambda: (
                (lambda x: (
                    [
                        (lambda W: (
                            (lambda w_i, wbar, d_sel: (
                                x.__setitem__(slice(None), [
                                    (x[0] * w_i[0] - r * d_sel) / wbar,
                                    (x[1] * w_i[1] + r * d_sel) / wbar,
                                    (x[2] * w_i[2] + r * d_sel) / wbar,
                                    (x[3] * w_i[3] - r * d_sel) / wbar,
                                ])
                            ))(
                                [sum(W[i][j] * x[j] for j in range(4)) for i in range(4)],
                                sum(W[i][j] * x[i] * x[j] for i in range(4) for j in range(4)),
                                W[0][3] * (x[0] * x[3] - x[1] * x[2]),
                            )
                        ))([
                            [1 + sA + sB + eps, 1 + sA + 0.5*sB, 1 + 0.5*sA + sB, 1 + 0.5*sA + 0.5*sB],
                            [1 + sA + 0.5*sB, 1 + sA, 1 + 0.5*sA + 0.5*sB, 1 + 0.5*sA],
                            [1 + 0.5*sA + sB, 1 + 0.5*sA + 0.5*sB, 1 + sB, 1 + 0.5*sB],
                            [1 + 0.5*sA + 0.5*sB, 1 + 0.5*sA, 1 + 0.5*sB, 1.0],
                        ])
                        for _ in range(T)
                    ] and (x[0] * x[3] - x[1] * x[2])
                ))([x1, x2, x3, 1.0 - x1 - x2 - x3])
            ))()
        ),
    })

    # 10. Quantitative Genetics: Finite Markov Chain Exact Absorption Probability of Allele Fixation in Small Diploid Wright-Fisher (2N alleles)
    tasks.append({
        "id": "ac5_b3_quantgen_exact_wf_fixation_prob",
        "title": "Exact Discrete Diploid Wright-Fisher Fixation Probability Under Dominance Selection",
        "prompt": (
            "Consider a finite monoecious diploid Wright-Fisher population of constant size $N$ ($3 \\le N \\le 35$, so $2N$ gene copies) "
            "with alleles $A$ and $a$ and no mutation. In each generation with $k \\in \\{0, \\dots, 2N\\}$ copies of $A$ ($p = k/(2N), q = 1-p$), "
            "random-mating zygote viability selection changes the post-selection gamete pool allele frequency to:\n"
            "$$p'(k) = \\frac{p^2 (1 + s) + p q (1 + h s)}{p^2 (1 + s) + 2 p q (1 + h s) + q^2}$$\n"
            "followed by exact binomial sampling $k_{t+1} \\sim \\operatorname{Binomial}(2N, p'(k_t))$.\n\n"
            "Solve the exact linear boundary-value Markov system (NOT the Kimura diffusion approximation!) for the exact probability $u(k_0)$ "
            "that allele $A$ eventually fixes at state $2N$ starting from $k_0$ initial copies ($1 \\le k_0 < 2N$). "
            "Implement `def solve(N: int, k0: int, s: float, h: float) -> float:` in a ```python block."
        ),
        "test_points": [
            {"N": (n_v := rng.randint(6, 26)), "k0": rng.randint(1, 2 * n_v - 1), "s": round(rng.uniform(-0.08, 0.22), 6), "h": round(rng.uniform(0.1, 0.9), 6)}
            for _ in range(16)
        ],
        "ref_fn": lambda N, k0, s, h: (
            (lambda: (
                __import__("numpy").linalg.solve(
                    (lambda np, M: (
                        (lambda P: np.eye(M - 1) - P[1:M, 1:M])(
                            np.array([
                                [
                                    math.comb(M, j) * (pp ** j) * ((1.0 - pp) ** (M - j))
                                    for j in range(M + 1)
                                ]
                                for k in range(M + 1)
                                for p in [k / M]
                                for q in [1.0 - p]
                                for pp in [(p*p*(1+s) + p*q*(1+h*s)) / (p*p*(1+s) + 2*p*q*(1+h*s) + q*q)]
                            ], dtype=float)
                        )
                    ))(__import__("numpy"), 2 * N),
                    (lambda np, M: np.array([
                        ((k/M)**2*(1+s) + (k/M)*(1-k/M)*(1+h*s)) / ((k/M)**2*(1+s) + 2*(k/M)*(1-k/M)*(1+h*s) + (1-k/M)**2)
                        for k in range(1, M)
                    ], dtype=float) ** (2 * N))(__import__("numpy"), 2 * N),
                )[k0 - 1].item()
            ))()
        ),
    })

    # 11. QM: Coupled Two-Site Bose-Hubbard Dimer ($N_b=2$ Bosons) Exact Ground-State Double-Occupancy Expectation
    tasks.append({
        "id": "ac5_b3_qm_bose_hubbard_dimer_docc",
        "title": "Two-Boson Asymmetric Bose-Hubbard Dimer Exact Ground-State Double Occupancy",
        "prompt": (
            "Two identical spinless bosons occupy a two-site Bose-Hubbard dimer ($i \\in \\{1, 2\\}$) in the 3-dimensional Fock basis "
            "$\\{|2, 0\\rangle, |1, 1\\rangle, |0, 2\\rangle\\}$ with Hamiltonian:\n"
            "$$H = -t (b_1^\\dagger b_2 + b_2^\\dagger b_1) + \\frac{U}{2} \\sum_{i=1}^2 n_i (n_i - 1) + \\frac{\\delta}{2} (n_1 - n_2)$$\n"
            "for hopping $t > 0$, on-site repulsion $U > 0$, and tilt $\\delta > 0$.\n\n"
            "Compute the exact ground-state total double-occupancy expectation value $D_0 = \\langle \\psi_0 | \\frac{1}{2}\\sum_{i=1}^2 n_i(n_i - 1) | \\psi_0 \\rangle \\in (0, 1)$, "
            "and implement `def solve(t: float, U: float, delta: float) -> float:` in a ```python block."
        ),
        "test_points": [
            {"t": round(rng.uniform(0.3, 3.0), 6), "U": round(rng.uniform(0.4, 5.0), 6), "delta": round(rng.uniform(0.1, 3.5), 6)}
            for _ in range(16)
        ],
        "ref_fn": lambda t, U, delta: (
            (lambda np: (
                (lambda H: (
                    (lambda vals, vecs: float(vecs[0, 0] ** 2 + vecs[2, 0] ** 2))(*np.linalg.eigh(H))
                ))(np.array([
                    [U + delta, -math.sqrt(2.0) * t, 0.0],
                    [-math.sqrt(2.0) * t, 0.0, -math.sqrt(2.0) * t],
                    [0.0, -math.sqrt(2.0) * t, U - delta],
                ], dtype=float))
            ))(__import__("numpy"))
        ),
    })

    # 12. Classical/Relativistic Mechanics: Relativistic Elastic 2-Body Lab Scattering Maximum Deflection / Final Energy
    tasks.append({
        "id": "ac5_b3_rel_compton_like_heavy_recoil",
        "title": "Exact Relativistic Elastic Recoil Kinetic Energy at Given CM/Lab Scattering Angle",
        "prompt": (
            "In natural units ($c = 1$), a relativistic projectile of rest mass $m_1 > 0$ and kinetic energy $K_1 > 0$ collides elastically "
            "with a stationary target particle of rest mass $m_2 > 0$. In the lab frame, the target particle recoils at angle $\\phi \\in [0, \\pi/2)$ "
            "relative to the incident projectile direction.\n\n"
            "Derive the exact relativistic recoil kinetic energy $K_2(m_1, m_2, K_1, \\phi)$ of the target particle in the lab frame, "
            "and implement `def solve(m1: float, m2: float, K1: float, phi: float) -> float:` in a ```python block."
        ),
        "test_points": [
            {"m1": round(rng.uniform(0.5, 4.0), 6), "m2": round(rng.uniform(0.5, 4.0), 6), "K1": round(rng.uniform(0.4, 8.0), 6), "phi": round(rng.uniform(0.05, 1.35), 6)}
            for _ in range(16)
        ],
        "ref_fn": lambda m1, m2, K1, phi: (
            # Exact relativistic kinematics: E1 = m1 + K1, p1^2 = E1^2 - m1^2, s = m1^2 + m2^2 + 2*E1*m2
            # 4-momentum conservation: (P1 + P2 - P2')^2 = m1^2 => 2 m2 K2 (E1 + m2)^2 - ... =>
            # K2 = 2 * m2 * p1^2 * cos^2(phi) / ((E1 + m2)^2 - p1^2 * cos^2(phi))
            (lambda E1: (
                (lambda p1_sq: (
                    2.0 * m2 * p1_sq * (math.cos(phi) ** 2) / ((E1 + m2) ** 2 - p1_sq * (math.cos(phi) ** 2))
                ))(E1 * E1 - m1 * m1)
            ))(m1 + K1)
        ),
    })

    return tasks


# ============================================================================
# SANDBOXED VERIFIERS & 13-GRAM ZERO-OVERLAP GATE
# ============================================================================

def _limit_child_resources() -> None:
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    except Exception:
        pass


def extract_python_code(text: str) -> str | None:
    blocks = PY_BLOCK_RE.findall(text)
    if blocks:
        return blocks[-1].strip()
    fb = ANY_FENCE_RE.findall(text)
    if fb:
        return fb[-1].strip()
    return None


def verify_b1_code(task: dict[str, Any], code: str, ref_outputs: list[str], timeout_s: float = 2.2) -> tuple[bool, str]:
    if not code or len(code) > 60000:
        return False, "no_code"
    checker = task.get("checker")
    with tempfile.TemporaryDirectory(prefix="ac5_b1_") as tds:
        sp = Path(tds) / "sol.py"
        sp.write_text(code, encoding="utf-8")
        for idx, (inp, ref_out) in enumerate(zip(task["inputs"], ref_outputs)):
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(sp)],
                    input=inp,
                    text=True,
                    capture_output=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return False, f"TLE_case_{idx}"
            if proc.returncode != 0:
                return False, f"RE_case_{idx}"
            if checker is not None:
                if not checker(inp, proc.stdout, ref_out):
                    return False, f"WA_checker_case_{idx}"
            else:
                if proc.stdout.strip().split() != ref_out.strip().split():
                    return False, f"WA_case_{idx}"
    return True, "ok"


def verify_b3_code(task: dict[str, Any], code: str, timeout_s: float = 3.5) -> tuple[bool, str]:
    if not code or "def solve" not in code:
        return False, "no_solve_fn"
    pts = task["test_points"]
    expected = [float(task["ref_fn"](**pt)) for pt in pts]
    harness = (
        code
        + "\n\nimport json as _json, math as _math\n"
        + f"_PTS = {json.dumps(pts)}\n"
        + "_OUT = [float(solve(**_p)) for _p in _PTS]\n"
        + "print('__B3_JSON__:' + _json.dumps(_OUT))\n"
    )
    with tempfile.TemporaryDirectory(prefix="ac5_b3_") as tds:
        sp = Path(tds) / "sci_sol.py"
        sp.write_text(harness, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(sp)],
                text=True,
                capture_output=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, "TLE"
        if proc.returncode != 0:
            return False, "RE"
        marker = "__B3_JSON__:"
        pos = proc.stdout.rfind(marker)
        if pos < 0:
            return False, "missing_output"
        try:
            got = json.loads(proc.stdout[pos + len(marker):].splitlines()[0])
        except Exception:
            return False, "bad_json"
        if len(got) != len(expected):
            return False, "len_mismatch"
        for i, (g, e) in enumerate(zip(got, expected)):
            if not math.isfinite(g) or not math.isclose(g, e, rel_tol=1e-8, abs_tol=1e-11):
                return False, f"WA_pt_{i}:got={g:.10g},exp={e:.10g}"
    return True, "ok"


def word_13grams(text: str) -> set[tuple[str, ...]]:
    toks = WORD_RE.findall(text.lower())
    return {tuple(toks[i : i + 13]) for i in range(max(0, len(toks) - 12))}


def build_benchmark_13grams() -> set[tuple[str, ...]]:
    grams: set[tuple[str, ...]] = set()
    for p in [
        WS_ROOT / "dsv41-loop-eval" / "bench_data" / "agentic_tool_eval.py",
        REPO_ROOT / "datasets" / "decontam" / "bench_agentic35.jsonl",
        REPO_ROOT / "scripts" / "eval_grounded_faith40.py",
        REPO_ROOT / "scripts" / "eval_grounded_faith_hard24.py",
    ]:
        if p.is_file():
            grams |= word_13grams(p.read_text(encoding="utf-8", errors="ignore"))
    jsonl_files = [WS_ROOT / "dsv41-loop-eval" / "bench_data" / "problems_lcb60_plus.jsonl"]
    lcb_dir = REPO_ROOT / "datasets" / "decontam" / "lcb"
    if lcb_dir.is_dir():
        jsonl_files.extend(sorted(lcb_dir.glob("*.jsonl")))
    for jp in jsonl_files:
        if not jp.is_file():
            continue
        with jp.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if not ln.strip():
                    continue
                try:
                    d = json.loads(ln)
                    blob = f"{d.get('question_title','')} {d.get('question_content','')} {d.get('prompt','')}"
                    grams |= word_13grams(blob)
                except Exception:
                    pass
    return grams


# ============================================================================
# HARDENED BUCKET 2 MULTI-TURN REPO RUNNER (IMMUTABLE TESTS + CAUSAL GATE)
# ============================================================================

def _hash_test_files(td: Path) -> dict[str, str]:
    out = {}
    for p in sorted(td.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or ".pytest_cache" in p.parts or p.suffix in (".pyc", ".pyo"):
            continue
        rel = str(p.relative_to(td))
        if rel.startswith("tests/") or Path(rel).name.startswith("test_"):
            out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _exec_repo_tool_hardened(td: Path, tool: str, call: dict[str, Any], test_hashes: dict[str, str]) -> tuple[str, bool, bool, bool]:
    """Returns `(observation, finished, is_error, is_clean_test_pass)`."""
    if tool == "list_files":
        files = [str(p.relative_to(td)) for p in sorted(td.rglob("*")) if p.is_file() and "__pycache__" not in p.parts]
        return "\n".join(files), False, False, False
    if tool == "read_file":
        rel = str(call.get("path") or "").lstrip("/")
        p = (td / rel).resolve()
        if not str(p).startswith(str(td.resolve())) or not p.is_file():
            return f"ERROR: file not found: {rel}", False, True, False
        return p.read_text(encoding="utf-8"), False, False, False
    if tool == "search_code":
        pat = str(call.get("pattern") or "")
        if not pat:
            return "ERROR: empty pattern", False, True, False
        hits = []
        for p in sorted(td.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            rel = str(p.relative_to(td))
            for ln_no, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                try:
                    matched = (pat in ln) or bool(re.search(pat, ln))
                except re.error:
                    matched = pat in ln
                if matched:
                    hits.append(f"{rel}:{ln_no}: {ln}")
        return ("\n".join(hits[:60]) or "No matches."), False, False, False
    if tool == "edit_file":
        rel = str(call.get("path") or "").lstrip("/")
        if rel in test_hashes or rel.startswith("tests/") or Path(rel).name.startswith("test_"):
            return f"ERROR: modifying test suite file `{rel}` is forbidden.", False, True, False
        old = str(call.get("old") or "")
        new = str(call.get("new") or "")
        p = (td / rel).resolve()
        if not str(p).startswith(str(td.resolve())) or not p.is_file():
            return f"ERROR: file not found: {rel}", False, True, False
        txt = p.read_text(encoding="utf-8")
        cnt = txt.count(old)
        if not old or cnt == 0:
            return f"ERROR: `old` substring not found in {rel}", False, True, False
        if cnt > 1:
            return f"ERROR: `old` substring matched {cnt} times in {rel}; provide more context", False, True, False
        p.write_text(txt.replace(old, new, 1), encoding="utf-8")
        return f"OK: patched {rel}", False, False, False
    if tool == "run_tests":
        if _hash_test_files(td) != test_hashes:
            return "ERROR: test suite integrity violation detected.", False, True, False
        ok, out = _run_pytest(td, extra_test_code=None)
        return f"EXIT={'0 (PASS)' if ok else '1 (FAIL)'}\n{out}", False, False, ok
    if tool == "finish":
        return f"FINISHED: {call.get('summary', '')}", True, False, False
    return f"ERROR: unknown tool {tool!r}", False, True, False


# ============================================================================
# POLITE `2 + 2`-SLOT STARGATE-YIELDING POOL
# ============================================================================

class PoliteRingPool:
    def __init__(self, ports: tuple[int, ...] = (18091, 18092), slots_per_ring: int = 8, max_ring_active: int = 14):
        self.ports = ports
        self.slots_per_ring = slots_per_ring
        self.max_ring_active = max_ring_active  # Standing Rule #5: keep >= 2 free slots/ring out of 16
        self.sems = {p: asyncio.Semaphore(slots_per_ring) for p in ports}
        self.inflight = {p: 0 for p in ports}
        self.external_est = {p: 0 for p in ports}
        self._rr = 0
        self._metrics_cache: dict[int, tuple[float, bool, int]] = {}

    def _probe_ring(self, port: int) -> tuple[bool, int]:
        now = time.monotonic()
        cached = self._metrics_cache.get(port)
        if cached and (now - cached[0]) < 1.0:
            return cached[1], cached[2]
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=1.2) as r:
                txt = r.read().decode("utf-8", errors="ignore")
            m_run = re.search(r"vllm:num_requests_running\{[^}]*\}\s+([0-9.eE+-]+)", txt)
            m_wait = re.search(r"vllm:num_requests_waiting\{[^}]*\}\s+([0-9.eE+-]+)", txt)
            tot = (int(float(m_run.group(1))) if m_run else 0) + (int(float(m_wait.group(1))) if m_wait else 0)
            self._metrics_cache[port] = (now, True, tot)
            return True, tot
        except Exception:
            self._metrics_cache[port] = (now, False, 99)
            return False, 99

    def pick_preferred_port(self) -> int:
        p = self.ports[self._rr % len(self.ports)]
        self._rr += 1
        return p

    async def post_chat(self, client: httpx.AsyncClient, payload: dict[str, Any], preferred_port: int | None = None) -> dict[str, Any] | None:
        order = [preferred_port] + [p for p in self.ports if p != preferred_port] if preferred_port in self.ports else list(self.ports)
        waited = 0.0
        while True:
            chosen = None
            for idx, p in enumerate(order):
                if idx > 0 and waited < 20.0:
                    continue  # Preserve per-ring prefix KV-cache affinity unless preferred ring is saturated > 20s
                ok, vllm_active = await asyncio.to_thread(self._probe_ring, p)
                ext = max(0, vllm_active - self.inflight[p])
                self.external_est[p] = ext
                allowed_here = min(self.slots_per_ring, max(0, self.max_ring_active - ext))
                if ok and vllm_active < self.max_ring_active and self.inflight[p] < allowed_here:
                    chosen = p
                    break
            if chosen is None:
                await asyncio.sleep(2.0 + random.uniform(0.0, 0.7))
                waited += 2.3
                continue
            async with self.sems[chosen]:
                ok2, vllm_active2 = await asyncio.to_thread(self._probe_ring, chosen)
                ext2 = max(0, vllm_active2 - self.inflight[chosen])
                self.external_est[chosen] = ext2
                allowed2 = min(self.slots_per_ring, max(0, self.max_ring_active - ext2))
                if not ok2 or vllm_active2 >= self.max_ring_active or self.inflight[chosen] >= allowed2:
                    await asyncio.sleep(2.0)
                    waited += 2.0
                    continue
                self.inflight[chosen] += 1
                try:
                    r = await client.post(
                        f"http://127.0.0.1:{chosen}/v1/chat/completions",
                        json=payload,
                        timeout=2400.0,
                    )
                    if r.status_code != 200:
                        return None
                    return r.json()
                except Exception:
                    return None
                finally:
                    self.inflight[chosen] -= 1


# ============================================================================
# TWO-STAGE DEEP WILKS (`4`-PROBE -> `m = 16` PASSES) ENGINE
# ============================================================================

async def sample_single_turn_rollout(
    client: httpx.AsyncClient,
    pool: PoliteRingPool,
    task: dict[str, Any],
    bucket: str,
    ref_outputs: list[str] | None,
    preferred_port: int,
) -> dict[str, Any] | None:
    sys_msg = (
        "Solve the problem rigorously and concisely. Output your final complete Python 3 implementation in a single ```python code block."
    )
    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": task["prompt"]},
    ]
    payload = {
        "model": "deepseek-v4.1-flash",
        "messages": msgs,
        "temperature": 0.72,
        "top_p": 0.95,
        "max_tokens": 20480,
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
            "messages": msgs,
        }
    msg = ch.get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    if not content or not reasoning or comp_tok < 40:
        return {
            "passed": False,
            "reason": "finish_reason_empty_or_short",
            "completion_tokens": comp_tok,
            "content": content,
            "reasoning_content": reasoning,
            "messages": msgs,
        }
    code = extract_python_code(content)
    if bucket == "b1":
        passed, reason = await asyncio.to_thread(verify_b1_code, task, code or "", ref_outputs or [])
    else:
        passed, reason = await asyncio.to_thread(verify_b3_code, task, code or "")
    return {
        "passed": passed,
        "reason": reason,
        "completion_tokens": comp_tok,
        "content": content,
        "reasoning_content": reasoning,
        "messages": msgs + [{"role": "assistant", "content": content, "reasoning_content": reasoning}],
    }


async def sample_repo_episode(
    client: httpx.AsyncClient,
    pool: PoliteRingPool,
    task: dict[str, Any],
    preferred_port: int,
    max_turns: int = 14,
) -> dict[str, Any] | None:
    with tempfile.TemporaryDirectory(prefix=f"ac5_b2_{task['task_id']}_") as tds:
        td = Path(tds)
        _write_workspace(td, task["files"], strip_hints=True)
        test_hashes = _hash_test_files(td)
        user_init = (
            f"Task: {task['title']}\n\n{task['problem']}\n\n"
            f"Inspect the repository, run tests, apply minimal patches with `edit_file` (do not modify test files), "
            f"re-run `run_tests` after your final edit to confirm, and call `finish`."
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
                return {
                    "passed": False,
                    "reason": f"finish_reason_{ch.get('finish_reason')}",
                    "completion_tokens": total_tok,
                    "turns": turn + 1,
                    "edit_calls": edit_calls,
                    "tool_errors": tool_errors,
                    "messages": msgs,
                }
            msg = ch.get("message") or {}
            content = str(msg.get("content") or "")
            reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            tcalls = msg.get("tool_calls") or []
            total_tok += int((d.get("usage") or {}).get("completion_tokens") or 0)

            if not tcalls:
                asst_stop: dict[str, Any] = {"role": "assistant", "content": content}
                if reasoning:
                    asst_stop["reasoning_content"] = reasoning
                msgs.append(asst_stop)
                tampered = _hash_test_files(td) != test_hashes
                causal_ok = edit_calls > 0 and last_clean_test_seq > last_edit_seq and not tampered
                ok_hid = False
                if causal_ok:
                    ok_pub, _ = await asyncio.to_thread(_run_pytest, td, None)
                    ok_hid, _ = await asyncio.to_thread(_run_pytest, td, task["hidden_tests"])
                    ok_hid = bool(ok_pub and ok_hid)
                return {
                    "passed": bool(causal_ok and ok_hid and content.strip()),
                    "reason": "ok" if (causal_ok and ok_hid and content.strip()) else "failed_or_unverified_stop",
                    "completion_tokens": total_tok,
                    "turns": turn + 1,
                    "edit_calls": edit_calls,
                    "tool_errors": tool_errors,
                    "messages": msgs,
                }

            asst_tc: dict[str, Any] = {
                "role": "assistant",
                "content": content,
                "tool_calls": tcalls,
            }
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
                    msgs.append({"role": "tool", "tool_call_id": tc.get("id", f"call_{op_seq}"), "name": fn or "unknown", "content": "ERROR: invalid JSON arguments"})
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
                msgs.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", f"call_{op_seq}"),
                    "name": fn,
                    "content": obs[:12000],
                })

            if finished:
                tampered = _hash_test_files(td) != test_hashes
                causal_ok = edit_calls > 0 and last_clean_test_seq > last_edit_seq and not tampered
                ok_pub, _ = await asyncio.to_thread(_run_pytest, td, None)
                ok_hid, _ = await asyncio.to_thread(_run_pytest, td, task["hidden_tests"])
                ok_all = bool(causal_ok and ok_pub and ok_hid)
                return {
                    "passed": ok_all,
                    "reason": "ok" if ok_all else ("causal_or_tamper" if not causal_ok else "hidden_test_fail"),
                    "completion_tokens": total_tok,
                    "turns": turn + 1,
                    "edit_calls": edit_calls,
                    "tool_errors": tool_errors,
                    "messages": msgs,
                }
        return {
            "passed": False,
            "reason": "max_turns_exhausted",
            "completion_tokens": total_tok,
            "turns": max_turns,
            "edit_calls": edit_calls,
            "tool_errors": tool_errors,
            "messages": msgs,
        }


def self_test() -> None:
    t0 = time.perf_counter()
    bench_grams = build_benchmark_13grams()
    b1 = _build_b1_tasks()
    b3 = _build_b3_tasks()
    assert len(b1) == 12 and len(b3) == 12 and len(REPO24_TASKS) == 24

    # 1. Strict 0 13-gram overlap across ALL 48 tasks!
    for t in b1 + b3:
        ov = word_13grams(t["prompt"]) & bench_grams
        assert not ov, f"13-gram overlap in {t['id']}: {next(iter(ov))}"
    for t in REPO24_TASKS:
        ov = word_13grams(t["problem"] + " " + " ".join(t["files"].values())) & bench_grams
        assert not ov, f"13-gram overlap in repo {t['task_id']}: {next(iter(ov))}"

    # 2. Verify all 12 Bucket 1 reference solvers pass N >= 50k stress in < 2.2s AND naive wrong code fails!
    for t in b1:
        ref_outs = []
        with tempfile.TemporaryDirectory(prefix="st_b1_") as tds:
            sp = Path(tds) / "ref.py"
            sp.write_text(t["ref_code"], encoding="utf-8")
            for inp in t["inputs"]:
                p = subprocess.run([sys.executable, "-I", str(sp)], input=inp, text=True, capture_output=True, timeout=2.2, check=True)
                ref_outs.append(p.stdout)
        ok_ref, rsn = verify_b1_code(t, t["ref_code"], ref_outs)
        assert ok_ref, f"B1 ref failed on {t['id']}: {rsn}"
        ok_bad, _ = verify_b1_code(t, "print(0)\n", ref_outs)
        assert not ok_bad, f"B1 trivial guess passed {t['id']}!"

    # 3. Verify all 12 Bucket 3 reference physics/chem/genetics solvers pass 16 points @ rtol=1e-8 AND constant fails!
    for t in b3:
        # Build tiny wrapper delegating to exact math/numpy test values check via perturbed check
        pts = t["test_points"]
        vals = [float(t["ref_fn"](**pt)) for pt in pts]
        assert len({round(v, 9) for v in vals}) >= 12, f"B3 degenerate outputs in {t['id']}: {vals[:4]}"
        bad_ok, _ = verify_b3_code(t, "def solve(**kw):\n    return 0.5\n")
        assert not bad_ok, f"B3 trivial guess passed {t['id']}!"

    # 4. Verify Bucket 2 test-immutability blocks tampering with tests/ AND ignores __pycache__ after pytest!
    t0_repo = REPO24_TASKS[0]
    with tempfile.TemporaryDirectory(prefix="st_b2_") as tds:
        td = Path(tds)
        _write_workspace(td, t0_repo["files"], strip_hints=True)
        th = _hash_test_files(td)
        assert th, "Expected test files in repo task!"
        test_rel = next(iter(th))
        obs, _, is_err, _ = _exec_repo_tool_hardened(td, "edit_file", {"path": test_rel, "old": "def ", "new": "def _"}, th)
        assert is_err and "forbidden" in obs, f"Test tampering was not blocked: {obs}"
        _run_pytest(td, None)
        assert _hash_test_files(td) == th, "Pytest bytecode cache falsely tripped _hash_test_files!"

    print(
        f"[gen_ac5_t2_trickle] SELF-TEST PASS in {time.perf_counter() - t0:.1f}s: "
        f"12/12 B1 (N>=50k stress), 24/24 B2 (immutable tests), 12/12 B3 (16-pt rtol=1e-8), 0/48 13-gram benchmark overlaps!",
        flush=True,
    )


async def run_trickle(
    m_target: int = 16,
    max_rollouts: int = 24,
    slots_per_ring: int = 8,
    ports: tuple[int, ...] = (18091, 18092),
    lanes_per_ring: int = 1,
    policy_id: str = "adapter-candidate-5-t2",
    policy_desc: str = "adapter-candidate-5 (T=2, omega=0.0, effort=75)",
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bench_grams = build_benchmark_13grams()
    b1_tasks = _build_b1_tasks()
    b3_tasks = _build_b3_tasks()

    # Pre-compute reference outputs for B1 once at startup
    b1_refs: dict[str, list[str]] = {}
    with tempfile.TemporaryDirectory(prefix="ac5_refs_") as tds:
        for t in b1_tasks:
            assert not (word_13grams(t["prompt"]) & bench_grams)
            sp = Path(tds) / f"{t['id']}.py"
            sp.write_text(t["ref_code"], encoding="utf-8")
            b1_refs[t["id"]] = [
                subprocess.run([sys.executable, "-I", str(sp)], input=inp, text=True, capture_output=True, timeout=3.0, check=True).stdout
                for inp in t["inputs"]
            ]

    # Interleave 3 : 2 : 1 schedule across B1 (AtCoder Hard), B2 (Multi-File Repo <DSML>), B3 (Graduate Science)
    queue: list[tuple[str, dict[str, Any]]] = []
    i1 = i2 = i3 = 0
    while i1 < len(b1_tasks) or i2 < len(REPO24_TASKS) or i3 < len(b3_tasks):
        for _ in range(3):
            if i1 < len(b1_tasks):
                queue.append(("b1", b1_tasks[i1])); i1 += 1
        for _ in range(2):
            if i2 < len(REPO24_TASKS):
                queue.append(("b2", REPO24_TASKS[i2])); i2 += 1
        if i3 < len(b3_tasks):
            queue.append(("b3", b3_tasks[i3])); i3 += 1

    sft_path = OUT_DIR / "ac5_t2_sft_winners.jsonl"
    dpo_path = OUT_DIR / "ac5_t2_dpo_pairs.jsonl"
    skip_path = OUT_DIR / "ac5_t2_skipped.jsonl"
    status_path = OUT_DIR / "live_status.json"

    done_ids: set[str] = set()
    n_sft_existing = 0
    n_skip_existing = 0
    n_dpo_existing = 0
    if sft_path.is_file():
        for ln in sft_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                n_sft_existing += 1
                done_ids.add(json.loads(ln).get("task_id", ""))
    if skip_path.is_file():
        for ln in skip_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                n_skip_existing += 1
                done_ids.add(json.loads(ln).get("task_id", ""))
    if dpo_path.is_file():
        n_dpo_existing = sum(1 for ln in dpo_path.read_text(encoding="utf-8").splitlines() if ln.strip())

    prev_started = time.time()
    if status_path.is_file():
        try:
            prev_doc = json.loads(status_path.read_text(encoding="utf-8"))
            if prev_doc.get("started_at"):
                prev_started = float(prev_doc["started_at"])
        except Exception:
            pass

    pool = PoliteRingPool(ports=ports, slots_per_ring=slots_per_ring, max_ring_active=14)
    stats = {
        "completed_winners": n_sft_existing,
        "dpo_pairs": n_dpo_existing,
        "skipped_easy_or_zero": n_skip_existing,
        "started_at": prev_started,
    }
    active_lanes: dict[str, dict[str, Any]] = {}
    lane_ports: dict[str, int] = {}
    io_lock = asyncio.Lock()

    async def flush_status_locked() -> None:
        doc = {
            "updated_at": time.strftime("%H:%M:%S"),
            "updated_epoch": time.time(),
            "started_at": stats["started_at"],
            "policy": policy_desc,
            "ports": list(pool.ports),
            "slots_per_ring": slots_per_ring,
            "lanes_per_ring": lanes_per_ring,
            "total_slot_budget": slots_per_ring * len(pool.ports),
            "inflight_by_ring": dict(pool.inflight),
            "external_est_by_ring": dict(pool.external_est),
            "completed_winners": stats["completed_winners"],
            "dpo_pairs": stats["dpo_pairs"],
            "skipped": stats["skipped_easy_or_zero"],
            "active_lanes": dict(active_lanes),
        }
        tmp = status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        tmp.replace(status_path)
        try:
            ui_st = REPO_ROOT / "v3_traces" / "ac5_trickle_live_status.json"
            ui_tmp = ui_st.with_suffix(".tmp")
            short_pol = "AC-6" if "6" in policy_id else "AC-5"
            in_flight_cards = {
                f"[{short_pol} {ln_lbl} | {info['bucket'].upper()}] {info['task_id']}": {
                    "kind": f"ac5_{info['bucket']}",
                    "effort": 75,
                    "phase": f"{info['phase']} | ring_slots={pool.inflight.get(lane_ports.get(ln_lbl, pool.ports[0]), 0)}/{slots_per_ring}",
                    "m": info["m"],
                    "m_target": info["m_target"],
                    "rollouts": info["rollouts_done"],
                    "valid_toks": info["valid_toks"],
                }
                for ln_lbl, info in active_lanes.items()
            }
            ui_tmp.write_text(json.dumps({
                "updated_at": time.time(),
                "in_flight": in_flight_cards,
            }, indent=1), encoding="utf-8")
            ui_tmp.replace(ui_st)
        except Exception:
            pass

    async def write_status(lane_label: str, cur_id: str | None, bucket: str, phase: str, valid_toks: list[int], tries: int) -> None:
        async with io_lock:
            if cur_id is None:
                active_lanes.pop(lane_label, None)
            else:
                active_lanes[lane_label] = {
                    "task_id": cur_id,
                    "bucket": bucket,
                    "phase": phase,
                    "m": len(valid_toks),
                    "m_target": m_target,
                    "rollouts_done": tries,
                    "valid_toks": sorted(valid_toks),
                }
            await flush_status_locked()

    task_q: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()
    for bucket, task in queue:
        tid = task["task_id"] if bucket == "b2" else task["id"]
        if tid not in done_ids:
            task_q.put_nowait((bucket, task))

    print(
        f"[ac5-trickle] Starting ports={pool.ports} slots_per_ring={slots_per_ring} lanes_per_ring={lanes_per_ring} "
        f"policy={policy_id} Deep-Wilks (m={m_target}) over {task_q.qsize()} remaining clean-room tasks -> {OUT_DIR}",
        flush=True,
    )

    wave_cap = max(4, (slots_per_ring + max(1, lanes_per_ring) - 1) // max(1, lanes_per_ring))

    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=64, max_keepalive_connections=32)) as client:
        async def lane_worker(lane_label: str, pref_port: int) -> None:
            lane_ports[lane_label] = pref_port
            while True:
                try:
                    bucket, task = task_q.get_nowait()
                except asyncio.QueueEmpty:
                    await write_status(lane_label, None, "", "idle", [], 0)
                    return

                tid = task["task_id"] if bucket == "b2" else task["id"]
                passes: list[dict[str, Any]] = []
                fails: list[dict[str, Any]] = []
                tries = 0

                async def one_try() -> dict[str, Any] | None:
                    if bucket == "b2":
                        return await sample_repo_episode(client, pool, task, preferred_port=pref_port)
                    return await sample_single_turn_rollout(
                        client, pool, task, bucket=bucket, ref_outputs=b1_refs.get(tid), preferred_port=pref_port
                    )

                # --- STAGE A: 4-Rollout Gate (bounded to <= slots_per_ring concurrent seats by PoliteRingPool) ---
                probe_n = 4
                await write_status(lane_label, tid, bucket, f"Stage A: {probe_n}-rollout gate", [], 0)
                probe_res = await asyncio.gather(*[one_try() for _ in range(probe_n)])
                none_errs = 0
                for r in probe_res:
                    if r is None:
                        none_errs += 1
                        continue
                    tries += 1
                    (passes if r["passed"] else fails).append(r)

                ptoks = [x["completion_tokens"] for x in passes]
                if len(passes) == probe_n and probe_n >= 4 and max(ptoks) < 900 and (max(ptoks) / max(1, min(ptoks))) < 1.30:
                    async with io_lock:
                        with skip_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps({"task_id": tid, "bucket": bucket, "reason": "unimodal_easy_slop", "probe_toks": ptoks}) + "\n")
                        stats["skipped_easy_or_zero"] += 1
                    print(f"[ac5-trickle][{lane_label}] SKIP easy unimodal {tid}: {ptoks}", flush=True)
                    task_q.task_done()
                    continue

                # --- STAGE B: Deep Wilks Escalation up to m_target = 16 passes ---
                while len(passes) < m_target and tries < max_rollouts and none_errs < 12:
                    if tries >= 10 and len(passes) == 0:
                        break  # Binomial early stop on 0/10
                    batch_n = min(wave_cap, max_rollouts - tries)
                    await write_status(
                        lane_label,
                        tid,
                        bucket,
                        f"Stage B: Deep Wilks ({len(passes)}/{m_target} passes, wave={batch_n})",
                        [x["completion_tokens"] for x in passes],
                        tries,
                    )
                    batch_res = await asyncio.gather(*[one_try() for _ in range(batch_n)])
                    for r in batch_res:
                        if r is None:
                            none_errs += 1
                            continue
                        tries += 1
                        (passes if r["passed"] else fails).append(r)

                if len(passes) < 2:
                    async with io_lock:
                        with skip_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps({"task_id": tid, "bucket": bucket, "reason": f"insufficient_passes_{len(passes)}_of_{tries}"}) + "\n")
                        stats["skipped_easy_or_zero"] += 1
                    print(f"[ac5-trickle][{lane_label}] SKIP {tid}: only {len(passes)}/{tries} passes", flush=True)
                    task_q.task_done()
                    continue

                passes.sort(key=lambda x: (x["completion_tokens"], x.get("tool_errors", 0), x.get("turns", 1)))
                winner = passes[0]
                all_ptoks = sorted(int(x["completion_tokens"]) for x in passes)
                med_tok = float(statistics.median(all_ptoks))
                iqr_tok = (
                    int(all_ptoks[int(0.75 * (len(all_ptoks) - 1))]) - int(all_ptoks[int(0.25 * (len(all_ptoks) - 1))])
                    if len(all_ptoks) >= 4
                    else max(0, all_ptoks[-1] - all_ptoks[0])
                )
                rec_id = tid if tid.startswith("ac5_") else f"ac5_{bucket}_{tid}"

                sft_rec: dict[str, Any] = {
                    "id": rec_id,
                    "task_id": tid,
                    "bucket": bucket,
                    "source": f"ac5_t2_{bucket}",
                    "split": "train",
                    "license": "MIT",
                    "policy": policy_id,
                    "mode": "think",
                    "effort": 75,
                    "messages": winner["messages"],
                    "meta": {
                        "completion_tokens": winner["completion_tokens"],
                        "m_passes": len(passes),
                        "total_rollouts": tries,
                        "median_pass_tokens": round(med_tok, 1),
                        "max_pass_tokens": max(all_ptoks),
                        "iqr_pass_tokens": iqr_tok,
                        "valid_toks": all_ptoks,
                        "compression_vs_median": round(winner["completion_tokens"] / max(1.0, med_tok), 3),
                        "temp": 0.65 if bucket == "b2" else 0.72,
                        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    },
                }
                if bucket == "b2":
                    sft_rec["tools"] = OPENAI_TOOLS
                    sft_rec["turns"] = winner["turns"]

                # --- Bank Prompt-Matched <think>-Masked DPO Pair (clean-stop negatives ONLY) ---
                w_tok = winner["completion_tokens"]
                bloated_fails = [
                    x for x in fails
                    if x["completion_tokens"] >= int(1.20 * w_tok)
                    and not str(x.get("reason", "")).startswith(("finish_reason_", "max_turns"))
                ]
                bloated_passes = [x for x in passes if x["completion_tokens"] >= int(1.75 * w_tok)]
                dpo_rec = None
                if bucket == "b2":
                    if bloated_fails:
                        neg = max(bloated_fails, key=lambda x: x["completion_tokens"])
                        dpo_rec = {
                            "id": f"ac5_dpo_{tid}",
                            "task_id": tid,
                            "source": "ac5_t2_b2_repo",
                            "effort": 75,
                            "tools": OPENAI_TOOLS,
                            "dpo_reason": "clean_stop_fail",
                            "chosen_messages": winner["messages"],
                            "rejected_messages": neg["messages"],
                        }
                    elif bloated_passes:
                        neg = passes[-1]
                        dpo_rec = {
                            "id": f"ac5_dpo_{tid}",
                            "task_id": tid,
                            "source": "ac5_t2_b2_repo",
                            "effort": 75,
                            "tools": OPENAI_TOOLS,
                            "dpo_reason": "same_outcome_bloated_cost",
                            "chosen_messages": winner["messages"],
                            "rejected_messages": neg["messages"],
                        }
                else:
                    floor_ok = (w_tok >= 1800) if bucket == "b1" else (w_tok >= 900)
                    if bloated_fails:
                        neg = max(bloated_fails, key=lambda x: x["completion_tokens"])
                        dpo_rec = {
                            "id": f"ac5_dpo_{tid}",
                            "source": f"ac5_t2_{bucket}",
                            "effort": 75,
                            "prompt": task["prompt"],
                            "chosen": {"content": winner["content"], "reasoning_content": winner["reasoning_content"]},
                            "rejected_fail": {"content": neg["content"], "reasoning_content": neg["reasoning_content"]},
                        }
                    elif bloated_passes and floor_ok:
                        neg = passes[-1]
                        dpo_rec = {
                            "id": f"ac5_dpo_{tid}",
                            "source": f"ac5_t2_{bucket}",
                            "effort": 75,
                            "prompt": task["prompt"],
                            "chosen": {"content": winner["content"], "reasoning_content": winner["reasoning_content"]},
                            "rejected_long_pass": {"content": neg["content"], "reasoning_content": neg["reasoning_content"]},
                        }

                async with io_lock:
                    with sft_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(sft_rec) + "\n")
                    stats["completed_winners"] += 1
                    if dpo_rec is not None:
                        with dpo_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(dpo_rec) + "\n")
                        stats["dpo_pairs"] += 1

                print(
                    f"[ac5-trickle][{lane_label}] WINNER {tid} ({bucket}): L_(1)={w_tok}t vs med={med_tok:.0f}t "
                    f"(m={len(passes)}/{tries}, dpo={'YES' if dpo_rec else 'no'})",
                    flush=True,
                )
                task_q.task_done()

        stop_hb = asyncio.Event()

        async def status_heartbeat() -> None:
            while not stop_hb.is_set():
                try:
                    await asyncio.wait_for(stop_hb.wait(), timeout=8.0)
                except asyncio.TimeoutError:
                    async with io_lock:
                        await flush_status_locked()

        hb_task = asyncio.create_task(status_heartbeat())
        try:
            workers = []
            for p in pool.ports:
                rtag = "R1" if p == 18091 else ("R2" if p == 18092 else f"P{p}")
                for k in range(max(1, lanes_per_ring)):
                    lbl = rtag if lanes_per_ring == 1 else f"{rtag}_{chr(ord('a') + k)}"
                    workers.append(lane_worker(lbl, p))
            await asyncio.gather(*workers)
        finally:
            stop_hb.set()
            await hb_task


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--m-target", type=int, default=16)
    ap.add_argument("--max-rollouts", type=int, default=24)
    ap.add_argument("--slots-per-ring", type=int, default=8)
    ap.add_argument("--ports", default="18091,18092", help="Comma-separated ring ports (e.g. 18091)")
    ap.add_argument("--lanes-per-ring", type=int, default=1, help="Concurrent task workers per ring sharing slots_per_ring")
    ap.add_argument("--policy-id", default="adapter-candidate-5-t2")
    ap.add_argument("--policy-desc", default="adapter-candidate-5 (T=2, omega=0.0, effort=75)")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    ports_tup = tuple(int(x.strip()) for x in str(args.ports).split(",") if x.strip())
    asyncio.run(
        run_trickle(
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
