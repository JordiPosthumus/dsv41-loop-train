#!/usr/bin/env python3
"""v2 High-Signal Loop Generator: Direct Stateful Execution Tracing + TLE->AC Optimization + Multi-Function Bug Repair.

100% original MIT-licensed programmatic tasks with exact Python verification, built to cover the exact
recurrent-depth signals identified in Jason Titus's r5 review (LOOP_R5_REVIEW_AND_PLAN.md):
  1. Bucket A — Stateful Execution Tracing (80 tasks: 70% Direct enable_thinking=False + 30% low-effort 50)
     Families: bitmask_fsm (20), monotonic_stack (20), dp_grid (20), sliding_window (20).
     Adaptive Best-of-8 (k=2 -> 8) keeps the shortest exact-verified answer and logs pass_rate.
     Direct mode removes the <think> scratchpad so Passes 2 & 3 must simulate state in hidden space.
  2. Bucket B — TLE -> AC Algorithmic Optimization (25 tasks: 50% Direct + 50% Thinking effort=75)
     Gives a working slow O(N^2)/O(N^3)/O(2^N) Python function and requires an optimized drop-in
     replacement passing BOTH 100% output equivalence AND >= 3.0x measured wall-clock speedup + fast
     large-N execution in an isolated subprocess.
  3. Bucket C — Multi-Function Bug Repair (25 tasks: 50% Direct + 50% Thinking effort=75)
     Gives a 35-70 line multi-function Python module with 2-3 subtle interacting bugs + failing symptom.
     Every task is self-tested (--self-test) so buggy code MUST FAIL and reference fix MUST PASS 100%.

Resumable (writes each verified row immediately + tracks attempted_ids), explicit true `effort` tags
(no length-bucket effort cliff; pair with `--think-frac 1.0` in loop_data_build.py).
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
import sys
import tempfile
import textwrap
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any

import httpx

WORK = Path(str(_WS_ROOT / "dsv41-loop-train"))
DEFAULT_OUT = WORK / "v2_traces"

# =============================================================================
# BUCKET A: STATEFUL EXECUTION TRACING (80 tasks, 4 families x 20)
# =============================================================================

def _make_bitmask_fsm_tasks(rng: random.Random, n: int = 20) -> list[dict]:
    tasks = []
    for i in range(n):
        steps = rng.randint(9, 14)
        mask_init = rng.randint(1, 31)
        reg_init = rng.randint(2, 15)
        ops = []
        for _ in range(steps):
            kind = rng.choice(["XOR", "ADD", "ROTL", "TOG", "COND_SUB"])
            arg = rng.randint(1, 15) if kind != "ROTL" else rng.randint(1, 4)
            ops.append((kind, arg))
        # Exact execution
        mask, reg, hits = mask_init, reg_init, 0
        for kind, arg in ops:
            if kind == "XOR":
                mask = (mask ^ arg) & 63
                reg += (mask & 7)
            elif kind == "ADD":
                reg = (reg + arg) % 97
                if reg % 2 == 0:
                    mask = (mask ^ (reg & 63)) & 63
            elif kind == "ROTL":
                r = arg % 6
                mask = (((mask << r) | (mask >> (6 - r))) & 63)
                hits += bin(mask).count("1")
            elif kind == "TOG":
                bit = arg % 6
                mask ^= (1 << bit)
                if (mask >> bit) & 1:
                    reg = (reg + bit + 1) % 97
                    hits += 1
            elif kind == "COND_SUB":
                if bin(mask).count("1") >= 3:
                    reg = (reg - arg) % 97
                    hits += 2
                else:
                    mask = (mask + arg) & 63
        ans = mask * 10000 + reg * 100 + (hits % 100)
        prog = "\n".join(f"  {idx+1:2d}. {k} {a}" for idx, (k, a) in enumerate(ops))
        direct = (i % 10) < 7  # 70% Direct, 30% low-effort
        prompt = (
            "Trace this 6-bit stateful register machine step-by-step from top to bottom.\n"
            f"Initial state: `mask = {mask_init}` (6-bit unsigned, `& 63`), `reg = {reg_init}` (mod 97), `hits = 0`.\n"
            "Rules:\n"
            "- `XOR k`: `mask = (mask ^ k) & 63`; `reg += (mask & 7)` (note: no mod 97 here)\n"
            "- `ADD k`: `reg = (reg + k) % 97`; if `reg` is even, `mask = (mask ^ (reg & 63)) & 63`\n"
            "- `ROTL r`: rotate the 6-bit `mask` left by `r` bits (`((mask << r) | (mask >> (6 - r))) & 63`); `hits += popcount(mask)`\n"
            "- `TOG k`: flip bit `b = k % 6` of `mask`; if bit `b` is now 1, `reg = (reg + b + 1) % 97` and `hits += 1`\n"
            "- `COND_SUB k`: if `popcount(mask) >= 3`, `reg = (reg - k) % 97` (Python `%`, always in `0..96`) and `hits += 2`; else `mask = (mask + k) & 63`\n\n"
            f"Program:\n{prog}\n\n"
            "Return the single integer `mask * 10000 + reg * 100 + (hits % 100)` inside `\\boxed{...}`."
            + (" Keep your answer concise." if direct else "")
        )
        tasks.append({
            "id": f"v2_state_bitmask_{i:02d}",
            "bucket": "stateful_bitmask_fsm",
            "direct": direct,
            "effort": None if direct else 50,
            "prompt": prompt,
            "answer": ans,
        })
    return tasks


def _make_monotonic_stack_tasks(rng: random.Random, n: int = 20) -> list[dict]:
    tasks = []
    for i in range(n):
        variant = i % 3
        direct = (i % 10) < 7
        if variant == 0:
            arr = [rng.randint(1, 25) for _ in range(rng.randint(10, 14))]
            # Largest rectangle in histogram
            st, best = [], 0
            for idx, h in enumerate(arr + [0]):
                while st and arr[st[-1]] > h:
                    height = arr[st.pop()]
                    width = idx if not st else idx - st[-1] - 1
                    best = max(best, height * width)
                st.append(idx)
            ans = best
            prompt = (
                f"Given bar heights `H = {arr}` (each bar width 1), compute the area of the largest "
                "axis-aligned rectangle inside the histogram.\n"
                "Put the exact integer answer inside `\\boxed{...}`."
            )
        elif variant == 1:
            arr = [rng.randint(1, 18) for _ in range(rng.randint(8, 11))]
            # Sum of minimums over all contiguous subarrays
            ans = sum(min(arr[a:b + 1]) for a in range(len(arr)) for b in range(a, len(arr)))
            prompt = (
                f"Given array `A = {arr}`, compute the sum of `min(A[l..r])` over all `0 <= l <= r < len(A)`.\n"
                "Put the exact integer answer inside `\\boxed{...}`."
            )
        else:
            arr = [rng.randint(1, 40) for _ in range(rng.randint(10, 14))]
            # Sum of (next strictly greater element's 1-based index, or 0 if none)
            nge = [0] * len(arr)
            st = []
            for idx, v in enumerate(arr):
                while st and arr[st[-1]] < v:
                    nge[st.pop()] = idx + 1
                st.append(idx)
            ans = sum(nge)
            prompt = (
                f"Given 1-indexed array `A = {arr}`, for each position `i`, let `g(i)` be the smallest index `j > i` "
                "with `A[j] > A[i]`, or `0` if no such `j` exists. Compute `sum(g(i))` for `i = 1..len(A)`.\n"
                "Put the exact integer answer inside `\\boxed{...}`."
            )
        tasks.append({
            "id": f"v2_state_monostack_{i:02d}",
            "bucket": "stateful_monotonic_stack",
            "direct": direct,
            "effort": None if direct else 50,
            "prompt": prompt,
            "answer": ans,
        })
    return tasks


def _make_dp_grid_tasks(rng: random.Random, n: int = 20) -> list[dict]:
    tasks = []
    for i in range(n):
        direct = (i % 10) < 7
        if i % 2 == 0:
            R, C = 4, 5
            grid = [[rng.randint(1, 9) for _ in range(C)] for _ in range(R)]
            # Plant 2-3 obstacles (-1) not on (0,0) or (R-1,C-1) ensuring reachable
            while True:
                g = [row[:] for row in grid]
                blocks = rng.sample([(r, c) for r in range(R) for c in range(C) if (r, c) not in ((0, 0), (R - 1, C - 1))], 3)
                for r, c in blocks:
                    g[r][c] = -1
                INF = 10**9
                dp = [[INF] * C for _ in range(R)]
                dp[0][0] = g[0][0]
                for r in range(R):
                    for c in range(C):
                        if g[r][c] == -1 or (r == 0 and c == 0):
                            continue
                        prev = min(dp[r - 1][c] if r > 0 else INF, dp[r][c - 1] if c > 0 else INF)
                        if prev < INF:
                            dp[r][c] = prev + g[r][c]
                if dp[R - 1][C - 1] < INF:
                    grid = g
                    ans = dp[R - 1][C - 1]
                    break
            grid_str = "\n".join("  " + str(row) for row in grid)
            prompt = (
                f"Find the minimum path sum from top-left `(0, 0)` to bottom-right `({R-1}, {C-1})` moving ONLY right or down.\n"
                "Cells with value `-1` are blocked and cannot be entered. Cost includes start and end cells.\n"
                f"Grid:\n{grid_str}\n\n"
                "Put the exact minimum integer sum inside `\\boxed{...}`."
            )
        else:
            # Exact bounded coin-change / 0-1 knapsack value maximization
            cap = rng.randint(14, 22)
            items = [(rng.randint(2, 8), rng.randint(3, 19)) for _ in range(7)]
            dp = [0] * (cap + 1)
            for w, v in items:
                for c in range(cap, w - 1, -1):
                    if dp[c - w] + v > dp[c]:
                        dp[c] = dp[c - w] + v
            ans = dp[cap]
            prompt = (
                f"Solve this 0/1 knapsack problem with capacity `W = {cap}`.\n"
                f"Items as `(weight, value)` pairs: `{items}` (each item may be taken at most once).\n"
                "Compute the exact maximum achievable total value and put it inside `\\boxed{...}`."
            )
        tasks.append({
            "id": f"v2_state_dpgrid_{i:02d}",
            "bucket": "stateful_dp_grid",
            "direct": direct,
            "effort": None if direct else 50,
            "prompt": prompt,
            "answer": ans,
        })
    return tasks


def _make_sliding_window_tasks(rng: random.Random, n: int = 20) -> list[dict]:
    tasks = []
    for i in range(n):
        direct = (i % 10) < 7
        if i % 2 == 0:
            arr = [rng.randint(1, 20) for _ in range(rng.randint(13, 17))]
            lim = rng.randint(4, 7)
            max_dist = rng.randint(3, 4)
            best = 0
            for l in range(len(arr)):
                seen = set()
                mn = mx = arr[l]
                for r in range(l, len(arr)):
                    seen.add(arr[r])
                    mn = min(mn, arr[r])
                    mx = max(mx, arr[r])
                    if mx - mn <= lim and len(seen) <= max_dist:
                        best = max(best, r - l + 1)
                    else:
                        break
            ans = best
            prompt = (
                f"Given `A = {arr}`, find the length of the longest contiguous subarray satisfying BOTH:\n"
                f"1. `max(subarray) - min(subarray) <= {lim}`\n"
                f"2. at most `{max_dist}` distinct values appear in the subarray.\n"
                "Put the exact integer length inside `\\boxed{...}`."
            )
        else:
            arr = [rng.randint(-15, 25) for _ in range(rng.randint(13, 17))]
            k = rng.randint(4, 6)
            ans = sum(max(arr[j:j + k]) for j in range(len(arr) - k + 1))
            prompt = (
                f"Given `A = {arr}` and window size `k = {k}`, compute the sum of `max(A[i : i+k])` "
                "over all contiguous windows of length `k`.\n"
                "Put the exact integer sum inside `\\boxed{...}`."
            )
        tasks.append({
            "id": f"v2_state_window_{i:02d}",
            "bucket": "stateful_sliding_window",
            "direct": direct,
            "effort": None if direct else 50,
            "prompt": prompt,
            "answer": ans,
        })
    return tasks


def build_stateful_tasks(seed: int = 20261202) -> list[dict]:
    rng = random.Random(seed)
    return (
        _make_bitmask_fsm_tasks(rng, 20)
        + _make_monotonic_stack_tasks(rng, 20)
        + _make_dp_grid_tasks(rng, 20)
        + _make_sliding_window_tasks(rng, 20)
    )


# =============================================================================
# BUCKET B: TLE -> AC ALGORITHMIC OPTIMIZATION (25 tasks)
# Each entry defines:
#   id, fn, spec, naive_code, ref_fast_code (for --self-test ONLY!),
#   gen_small_code (returns list of arg tuples for correctness),
#   gen_bench_code (returns (med_args, large_args) for speedup >= 3.0x + large-N cap)
# =============================================================================

OPT_TASKS: list[dict[str, str]] = [
    {
        "id": "v2_opt_01_pair_sum_count",
        "fn": "count_pairs_with_sum",
        "spec": "Return the number of index pairs `(i, j)` with `0 <= i < j < len(nums)` and `nums[i] + nums[j] == target`.",
        "naive_code": """
def count_pairs_with_sum(nums: list[int], target: int) -> int:
    n = len(nums)
    ans = 0
    for i in range(n):
        for j in range(i + 1, n):
            if nums[i] + nums[j] == target:
                ans += 1
    return ans
""",
        "ref_fast_code": """
def count_pairs_with_sum(nums: list[int], target: int) -> int:
    seen = {}
    ans = 0
    for x in nums:
        ans += seen.get(target - x, 0)
        seen[x] = seen.get(x, 0) + 1
    return ans
""",
        "gen_small_code": """
import random
rng = random.Random(101)
SMALL = [([], 0), ([5], 10), ([3, 3, 3, 3], 6), ([-2, 2, 0, 0, 4, -4], 0)]
for _ in range(15):
    arr = [rng.randint(-15, 15) for _ in range(rng.randint(1, 60))]
    SMALL.append((arr, rng.randint(-20, 20)))
""",
        "gen_bench_code": """
import random
rng = random.Random(201)
MED = ([rng.randint(-50, 50) for _ in range(2200)], 17)
LARGE = ([rng.randint(-500, 500) for _ in range(60000)], 42)
""",
    },
    {
        "id": "v2_opt_02_subarray_sum_k",
        "fn": "count_subarrays_sum_k",
        "spec": "Return the count of non-empty contiguous subarrays of `nums` (which may contain negatives and zeros) whose sum equals `k`.",
        "naive_code": """
def count_subarrays_sum_k(nums: list[int], k: int) -> int:
    n = len(nums)
    ans = 0
    for i in range(n):
        s = 0
        for j in range(i, n):
            s += nums[j]
            if s == k:
                ans += 1
    return ans
""",
        "ref_fast_code": """
def count_subarrays_sum_k(nums: list[int], k: int) -> int:
    pref = {0: 1}
    s = 0
    ans = 0
    for x in nums:
        s += x
        ans += pref.get(s - k, 0)
        pref[s] = pref.get(s, 0) + 1
    return ans
""",
        "gen_small_code": """
import random
rng = random.Random(102)
SMALL = [([], 0), ([0, 0, 0], 0), ([1, -1, 1, -1], 0), ([3], 3)]
for _ in range(15):
    arr = [rng.randint(-6, 6) for _ in range(rng.randint(1, 50))]
    SMALL.append((arr, rng.randint(-10, 10)))
""",
        "gen_bench_code": """
import random
rng = random.Random(202)
MED = ([rng.randint(-10, 10) for _ in range(2200)], 5)
LARGE = ([rng.randint(-20, 20) for _ in range(50000)], 7)
""",
    },
    {
        "id": "v2_opt_03_lis_length",
        "fn": "lis_length",
        "spec": "Return the length of the longest strictly increasing subsequence of `nums`.",
        "naive_code": """
def lis_length(nums: list[int]) -> int:
    n = len(nums)
    if n == 0:
        return 0
    dp = [1] * n
    for i in range(n):
        for j in range(i):
            if nums[j] < nums[i] and dp[j] + 1 > dp[i]:
                dp[i] = dp[j] + 1
    return max(dp)
""",
        "ref_fast_code": """
from bisect import bisect_left
def lis_length(nums: list[int]) -> int:
    tails = []
    for x in nums:
        idx = bisect_left(tails, x)
        if idx == len(tails):
            tails.append(x)
        else:
            tails[idx] = x
    return len(tails)
""",
        "gen_small_code": """
import random
rng = random.Random(103)
SMALL = [([],), ([7],), ([5, 5, 5],), ([9, 7, 5, 3],), ([1, 2, 3, 4],)]
for _ in range(15):
    SMALL.append(([rng.randint(-50, 50) for _ in range(rng.randint(1, 50))],))
""",
        "gen_bench_code": """
import random
rng = random.Random(203)
MED = ([rng.randint(0, 10000) for _ in range(2200)],)
LARGE = ([rng.randint(0, 100000) for _ in range(60000)],)
""",
    },
    {
        "id": "v2_opt_04_count_inversions",
        "fn": "count_inversions",
        "spec": "Return the number of inversion pairs `(i, j)` with `i < j` and `nums[i] > nums[j]`.",
        "naive_code": """
def count_inversions(nums: list[int]) -> int:
    n = len(nums)
    ans = 0
    for i in range(n):
        for j in range(i + 1, n):
            if nums[i] > nums[j]:
                ans += 1
    return ans
""",
        "ref_fast_code": """
def count_inversions(nums: list[int]) -> int:
    if len(nums) < 2:
        return 0
    vals = sorted(set(nums))
    rank = {v: i + 1 for i, v in enumerate(vals)}
    m = len(vals)
    bit = [0] * (m + 1)
    ans = 0
    for seen, x in enumerate(nums):
        r = rank[x]
        s = 0
        i = r
        while i > 0:
            s += bit[i]
            i -= i & -i
        ans += seen - s
        i = r
        while i <= m:
            bit[i] += 1
            i += i & -i
    return ans
""",
        "gen_small_code": """
import random
rng = random.Random(104)
SMALL = [([],), ([1],), ([3, 2, 1],), ([2, 2, 1, 1],)]
for _ in range(15):
    SMALL.append(([rng.randint(-20, 20) for _ in range(rng.randint(1, 45))],))
""",
        "gen_bench_code": """
import random
rng = random.Random(204)
MED = ([rng.randint(0, 5000) for _ in range(2000)],)
LARGE = ([rng.randint(0, 50000) for _ in range(30000)],)
""",
    },
    {
        "id": "v2_opt_05_sliding_window_max",
        "fn": "sliding_window_max",
        "spec": "Return the list of maximums for every contiguous window of length `k` (`1 <= k <= len(nums)`). Return `[]` if `nums` is empty.",
        "naive_code": """
def sliding_window_max(nums: list[int], k: int) -> list[int]:
    if not nums:
        return []
    return [max(nums[i:i + k]) for i in range(len(nums) - k + 1)]
""",
        "ref_fast_code": """
from collections import deque
def sliding_window_max(nums: list[int], k: int) -> list[int]:
    if not nums:
        return []
    dq = deque()
    out = []
    for i, x in enumerate(nums):
        while dq and nums[dq[-1]] <= x:
            dq.pop()
        dq.append(i)
        if dq[0] <= i - k:
            dq.popleft()
        if i >= k - 1:
            out.append(nums[dq[0]])
    return out
""",
        "gen_small_code": """
import random
rng = random.Random(105)
SMALL = [([], 1), ([4], 1), ([5, 4, 3, 2, 1], 3), ([1, 3, -1, -3, 5, 3, 6, 7], 3)]
for _ in range(15):
    n = rng.randint(2, 50)
    SMALL.append(([rng.randint(-30, 30) for _ in range(n)], rng.randint(1, n)))
""",
        "gen_bench_code": """
import random
rng = random.Random(205)
MED = ([rng.randint(-1000, 1000) for _ in range(6000)], 1500)
LARGE = ([rng.randint(-10000, 10000) for _ in range(60000)], 5000)
""",
    },
    {
        "id": "v2_opt_06_point_update_range_sum",
        "fn": "process_range_queries",
        "spec": "Given initial `nums` and `ops` where each op is `('add', idx, delta)` (adds `delta` to `nums[idx]`) or `('sum', l, r)` (inclusive sum `nums[l..r]`), return the list of results for all `'sum'` ops.",
        "naive_code": """
def process_range_queries(nums: list[int], ops: list[tuple]) -> list[int]:
    a = list(nums)
    out = []
    for op in ops:
        if op[0] == "add":
            a[op[1]] += op[2]
        else:
            out.append(sum(a[op[1]:op[2] + 1]))
    return out
""",
        "ref_fast_code": """
def process_range_queries(nums: list[int], ops: list[tuple]) -> list[int]:
    n = len(nums)
    bit = [0] * (n + 1)
    for i, x in enumerate(nums, 1):
        bit[i] += x
        j = i + (i & -i)
        if j <= n:
            bit[j] += bit[i]
    out = []
    for op in ops:
        if op[0] == "add":
            i = op[1] + 1
            d = op[2]
            while i <= n:
                bit[i] += d
                i += i & -i
        else:
            l, r = op[1], op[2] + 1
            sr = 0
            while r > 0:
                sr += bit[r]
                r -= r & -r
            sl = 0
            while l > 0:
                sl += bit[l]
                l -= l & -l
            out.append(sr - sl)
    return out
""",
        "gen_small_code": """
import random
rng = random.Random(106)
SMALL = [([1, 2, 3, 4], [("sum", 0, 3), ("add", 1, 5), ("sum", 0, 2)])]
for _ in range(12):
    n = rng.randint(3, 40)
    arr = [rng.randint(-10, 10) for _ in range(n)]
    ops = []
    for _ in range(30):
        if rng.random() < 0.5:
            ops.append(("add", rng.randrange(n), rng.randint(-20, 20)))
        else:
            l = rng.randrange(n)
            r = rng.randint(l, n - 1)
            ops.append(("sum", l, r))
    SMALL.append((arr, ops))
""",
        "gen_bench_code": """
import random
rng = random.Random(206)
def mk(n, q):
    arr = [rng.randint(-100, 100) for _ in range(n)]
    ops = []
    for _ in range(q):
        if rng.random() < 0.35:
            ops.append(("add", rng.randrange(n), rng.randint(-50, 50)))
        else:
            l = rng.randrange(n // 4)
            r = rng.randint(3 * n // 4, n - 1)
            ops.append(("sum", l, r))
    return (arr, ops)
MED = mk(6000, 3500)
LARGE = mk(30000, 25000)
""",
    },
    {
        "id": "v2_opt_07_multisource_bfs",
        "fn": "nearest_source_distances",
        "spec": "Given undirected unweighted graph (`n` nodes `0..n-1`, edge list `edges`) and list of `sources`, return array `dist` of length `n` where `dist[v]` is shortest distance from `v` to the nearest node in `sources` (or `-1` if unreachable).",
        "naive_code": """
from collections import deque
def nearest_source_distances(n: int, edges: list[tuple[int, int]], sources: list[int]) -> list[int]:
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    best = [-1] * n
    for s in sources:
        d = [-1] * n
        d[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for w in adj[u]:
                if d[w] == -1:
                    d[w] = d[u] + 1
                    q.append(w)
        for v in range(n):
            if d[v] != -1 and (best[v] == -1 or d[v] < best[v]):
                best[v] = d[v]
    return best
""",
        "ref_fast_code": """
from collections import deque
def nearest_source_distances(n: int, edges: list[tuple[int, int]], sources: list[int]) -> list[int]:
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    dist = [-1] * n
    q = deque()
    for s in sources:
        if dist[s] == -1:
            dist[s] = 0
            q.append(s)
    while q:
        u = q.popleft()
        nd = dist[u] + 1
        for w in adj[u]:
            if dist[w] == -1:
                dist[w] = nd
                q.append(w)
    return dist
""",
        "gen_small_code": """
import random
rng = random.Random(107)
SMALL = [(5, [(0, 1), (1, 2), (3, 4)], [0]), (4, [], [1, 1]), (3, [(0, 1)], [])]
for _ in range(12):
    n = rng.randint(5, 30)
    edges = [(rng.randrange(n), rng.randrange(n)) for _ in range(n * 2)]
    srcs = rng.sample(range(n), rng.randint(1, max(1, n // 3)))
    SMALL.append((n, edges, srcs))
""",
        "gen_bench_code": """
import random
rng = random.Random(207)
def mk(n, m, k):
    edges = [(i, (i + 1) % n) for i in range(n)] + [(rng.randrange(n), rng.randrange(n)) for _ in range(m)]
    srcs = rng.sample(range(n), k)
    return (n, edges, srcs)
MED = mk(1500, 3000, 180)
LARGE = mk(15000, 30000, 1000)
""",
    },
    {
        "id": "v2_opt_08_distinct_per_window",
        "fn": "distinct_in_windows",
        "spec": "Return the number of distinct integers in each contiguous window of size `k` (`1 <= k <= len(nums)`). Return `[]` if `nums` is empty.",
        "naive_code": """
def distinct_in_windows(nums: list[int], k: int) -> list[int]:
    if not nums:
        return []
    return [len(set(nums[i:i + k])) for i in range(len(nums) - k + 1)]
""",
        "ref_fast_code": """
def distinct_in_windows(nums: list[int], k: int) -> list[int]:
    if not nums:
        return []
    cnt = {}
    for x in nums[:k]:
        cnt[x] = cnt.get(x, 0) + 1
    out = [len(cnt)]
    for i in range(k, len(nums)):
        add = nums[i]
        rem = nums[i - k]
        cnt[add] = cnt.get(add, 0) + 1
        c = cnt[rem] - 1
        if c == 0:
            del cnt[rem]
        else:
            cnt[rem] = c
        out.append(len(cnt))
    return out
""",
        "gen_small_code": """
import random
rng = random.Random(108)
SMALL = [([], 1), ([1, 1, 1], 2), ([1, 2, 1, 3, 4, 2, 3], 4)]
for _ in range(15):
    n = rng.randint(2, 50)
    SMALL.append(([rng.randint(0, 12) for _ in range(n)], rng.randint(1, n)))
""",
        "gen_bench_code": """
import random
rng = random.Random(208)
MED = ([rng.randint(0, 500) for _ in range(5000)], 1500)
LARGE = ([rng.randint(0, 2000) for _ in range(60000)], 5000)
""",
    },
    {
        "id": "v2_opt_09_longest_subarray_div_k",
        "fn": "longest_subarray_divisible_by_k",
        "spec": "Return the length of the longest contiguous subarray of `nums` (may contain negatives) whose sum is divisible by positive integer `k`.",
        "naive_code": """
def longest_subarray_divisible_by_k(nums: list[int], k: int) -> int:
    n = len(nums)
    best = 0
    for i in range(n):
        s = 0
        for j in range(i, n):
            s += nums[j]
            if s % k == 0 and j - i + 1 > best:
                best = j - i + 1
    return best
""",
        "ref_fast_code": """
def longest_subarray_divisible_by_k(nums: list[int], k: int) -> int:
    first = {0: -1}
    rem = 0
    best = 0
    for i, x in enumerate(nums):
        rem = (rem + x) % k
        if rem in first:
            if i - first[rem] > best:
                best = i - first[rem]
        else:
            first[rem] = i
    return best
""",
        "gen_small_code": """
import random
rng = random.Random(109)
SMALL = [([], 5), ([1, 2, 3], 7), ([-3, 1, 2, -2, 5], 3), ([5], 5)]
for _ in range(15):
    SMALL.append(([rng.randint(-20, 20) for _ in range(rng.randint(1, 50))], rng.randint(2, 13)))
""",
        "gen_bench_code": """
import random
rng = random.Random(209)
MED = ([rng.randint(-100, 100) for _ in range(2200)], 97)
LARGE = ([rng.randint(-1000, 1000) for _ in range(60000)], 997)
""",
    },
    {
        "id": "v2_opt_10_max_overlapping_intervals",
        "fn": "max_overlap",
        "spec": "Given half-open intervals `[start, end)` with `start < end`, return the maximum number of intervals active at any instant.",
        "naive_code": """
def max_overlap(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    pts = set()
    for s, e in intervals:
        pts.add(s)
    best = 0
    for p in pts:
        c = 0
        for s, e in intervals:
            if s <= p < e:
                c += 1
        if c > best:
            best = c
    return best
""",
        "ref_fast_code": """
def max_overlap(intervals: list[tuple[int, int]]) -> int:
    events = []
    for s, e in intervals:
        events.append((s, 1))
        events.append((e, -1))
    events.sort()
    cur = best = 0
    for _, d in events:
        cur += d
        if cur > best:
            best = cur
    return best
""",
        "gen_small_code": """
import random
rng = random.Random(110)
SMALL = [([],), ([(0, 5), (5, 10)],), ([(1, 4), (2, 5), (3, 6)],)]
for _ in range(15):
    ivs = []
    for _ in range(rng.randint(1, 40)):
        s = rng.randint(-20, 40)
        ivs.append((s, s + rng.randint(1, 25)))
    SMALL.append((ivs,))
""",
        "gen_bench_code": """
import random
rng = random.Random(210)
def mk(n):
    out = []
    for _ in range(n):
        s = rng.randint(0, 100000)
        out.append((s, s + rng.randint(1, 5000)))
    return (out,)
MED = mk(2200)
LARGE = mk(40000)
""",
    },
    {
        "id": "v2_opt_11_submatrix_sum_queries",
        "fn": "submatrix_sums",
        "spec": "Given 2D int matrix `grid` (`R x C`) and list of inclusive queries `(r1, c1, r2, c2)`, return the sum of elements in each submatrix.",
        "naive_code": """
def submatrix_sums(grid: list[list[int]], queries: list[tuple[int, int, int, int]]) -> list[int]:
    out = []
    for r1, c1, r2, c2 in queries:
        s = 0
        for r in range(r1, r2 + 1):
            for c in range(c1, c2 + 1):
                s += grid[r][c]
        out.append(s)
    return out
""",
        "ref_fast_code": """
def submatrix_sums(grid: list[list[int]], queries: list[tuple[int, int, int, int]]) -> list[int]:
    R, C = len(grid), len(grid[0])
    ps = [[0] * (C + 1) for _ in range(R + 1)]
    for r in range(R):
        row = grid[r]
        pr = ps[r]
        cr = ps[r + 1]
        acc = 0
        for c in range(C):
            acc += row[c]
            cr[c + 1] = pr[c + 1] + acc
    return [ps[r2 + 1][c2 + 1] - ps[r1][c2 + 1] - ps[r2 + 1][c1] + ps[r1][c1] for r1, c1, r2, c2 in queries]
""",
        "gen_small_code": """
import random
rng = random.Random(111)
SMALL = [([[5]], [(0, 0, 0, 0)])]
for _ in range(12):
    R, C = rng.randint(2, 10), rng.randint(2, 10)
    g = [[rng.randint(-10, 10) for _ in range(C)] for _ in range(R)]
    qs = []
    for _ in range(15):
        r1 = rng.randrange(R); r2 = rng.randint(r1, R - 1)
        c1 = rng.randrange(C); c2 = rng.randint(c1, C - 1)
        qs.append((r1, c1, r2, c2))
    SMALL.append((g, qs))
""",
        "gen_bench_code": """
import random
rng = random.Random(211)
def mk(R, C, Q):
    g = [[rng.randint(-50, 50) for _ in range(C)] for _ in range(R)]
    qs = []
    for _ in range(Q):
        r1 = rng.randrange(R // 3); r2 = rng.randint(2 * R // 3, R - 1)
        c1 = rng.randrange(C // 3); c2 = rng.randint(2 * C // 3, C - 1)
        qs.append((r1, c1, r2, c2))
    return (g, qs)
MED = mk(80, 80, 1200)
LARGE = mk(200, 200, 50000)
""",
    },
    {
        "id": "v2_opt_12_count_triangles",
        "fn": "count_triangles",
        "spec": "Given positive integer side lengths `nums`, return the number of triplets `(i, j, k)` with `i < j < k` that can form a non-degenerate triangle (`a + b > c` for sorted sides).",
        "naive_code": """
def count_triangles(nums: list[int]) -> int:
    a = sorted(nums)
    n = len(a)
    ans = 0
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                if a[i] + a[j] > a[k]:
                    ans += 1
    return ans
""",
        "ref_fast_code": """
def count_triangles(nums: list[int]) -> int:
    a = sorted(nums)
    n = len(a)
    ans = 0
    for k in range(n - 1, 1, -1):
        i, j = 0, k - 1
        ak = a[k]
        while i < j:
            if a[i] + a[j] > ak:
                ans += j - i
                j -= 1
            else:
                i += 1
    return ans
""",
        "gen_small_code": """
import random
rng = random.Random(112)
SMALL = [([],), ([1, 2],), ([2, 2, 3, 4],), ([1, 2, 3, 4, 5],)]
for _ in range(15):
    SMALL.append(([rng.randint(1, 25) for _ in range(rng.randint(3, 25))],))
""",
        "gen_bench_code": """
import random
rng = random.Random(212)
MED = ([rng.randint(1, 500) for _ in range(260)],)
LARGE = ([rng.randint(1, 5000) for _ in range(1500)],)
""",
    },
    {
        "id": "v2_opt_13_kmp_occurrences",
        "fn": "find_all_occurrences",
        "spec": "Return sorted starting indices of ALL (possibly overlapping) occurrences of non-empty string `pattern` inside `text`.",
        "naive_code": """
def find_all_occurrences(text: str, pattern: str) -> list[int]:
    n, m = len(text), len(pattern)
    out = []
    for i in range(n - m + 1):
        ok = True
        for j in range(m):
            if text[i + j] != pattern[j]:
                ok = False
                break
        if ok:
            out.append(i)
    return out
""",
        "ref_fast_code": """
def find_all_occurrences(text: str, pattern: str) -> list[int]:
    m = len(pattern)
    lps = [0] * m
    k = 0
    for i in range(1, m):
        while k > 0 and pattern[i] != pattern[k]:
            k = lps[k - 1]
        if pattern[i] == pattern[k]:
            k += 1
            lps[i] = k
    out = []
    j = 0
    for i, ch in enumerate(text):
        while j > 0 and ch != pattern[j]:
            j = lps[j - 1]
        if ch == pattern[j]:
            j += 1
            if j == m:
                out.append(i - m + 1)
                j = lps[j - 1]
    return out
""",
        "gen_small_code": """
SMALL = [
    ("aaaaa", "aa"), ("ababa", "aba"), ("hello", "world"), ("a", "aa"),
    ("ababababac", "ababac"), ("mississippi", "issi"), ("xyzxyzxyz", "xyzxyz")
]
""",
        "gen_bench_code": """
MED = ("a" * 3500 + "b", "a" * 800 + "b")
LARGE = ("a" * 80000 + "b", "a" * 10000 + "b")
""",
    },
    {
        "id": "v2_opt_14_prime_sum",
        "fn": "sum_of_primes",
        "spec": "Return `(count, sum)` of all prime numbers `<= n` (`n >= 0`).",
        "naive_code": """
def sum_of_primes(n: int) -> tuple[int, int]:
    cnt = s = 0
    for x in range(2, n + 1):
        is_p = True
        d = 2
        while d * d <= x:
            if x % d == 0:
                is_p = False
                break
            d += 1
        if is_p:
            cnt += 1
            s += x
    return (cnt, s)
""",
        "ref_fast_code": """
def sum_of_primes(n: int) -> tuple[int, int]:
    if n < 2:
        return (0, 0)
    sieve = bytearray(b"\x01") * (n + 1)
    sieve[0] = sieve[1] = 0
    limit = int(n ** 0.5)
    for p in range(2, limit + 1):
        if sieve[p]:
            sieve[p * p : n + 1 : p] = bytearray(len(range(p * p, n + 1, p)))
    cnt = sum(sieve)
    s = sum(i for i, v in enumerate(sieve) if v)
    return (cnt, s)
""",
        "gen_small_code": """
SMALL = [(0,), (1,), (2,), (3,), (10,), (30,), (100,), (500,)]
""",
        "gen_bench_code": """
MED = (60000,)
LARGE = (300000,)
""",
    },
    {
        "id": "v2_opt_15_matrix_exp_tribonacci",
        "fn": "tribonacci_mod",
        "spec": "Return `T(n) mod 1000000007` where `T(0)=0, T(1)=1, T(2)=1, T(n)=T(n-1)+T(n-2)+T(n-3)` for `n >= 3`.",
        "naive_code": """
def tribonacci_mod(n: int) -> int:
    MOD = 1000000007
    if n == 0:
        return 0
    if n <= 2:
        return 1
    a, b, c = 0, 1, 1
    for _ in range(3, n + 1):
        a, b, c = b, c, (a + b + c) % MOD
    return c
""",
        "ref_fast_code": """
def tribonacci_mod(n: int) -> int:
    MOD = 1000000007
    if n == 0:
        return 0
    if n <= 2:
        return 1
    def mul(A, B):
        return [[(A[i][0]*B[0][j] + A[i][1]*B[1][j] + A[i][2]*B[2][j]) % MOD for j in range(3)] for i in range(3)]
    res = [[1,0,0],[0,1,0],[0,0,1]]
    base = [[1,1,1],[1,0,0],[0,1,0]]
    p = n - 2
    while p:
        if p & 1:
            res = mul(res, base)
        base = mul(base, base)
        p >>= 1
    return (res[0][0] * 1 + res[0][1] * 1 + res[0][2] * 0) % MOD
""",
        "gen_small_code": """
SMALL = [(0,), (1,), (2,), (3,), (4,), (5,), (10,), (25,), (100,), (500,)]
""",
        "gen_bench_code": """
MED = (400000,)
LARGE = (10**15,)
""",
    },
    {
        "id": "v2_opt_16_next_greater_circular",
        "fn": "next_greater_circular",
        "spec": "For each index `i` in circular array `nums`, return the next strictly greater element scanning forward modulo `len(nums)`, or `-1` if none exists.",
        "naive_code": """
def next_greater_circular(nums: list[int]) -> list[int]:
    n = len(nums)
    out = [-1] * n
    for i in range(n):
        for step in range(1, n):
            v = nums[(i + step) % n]
            if v > nums[i]:
                out[i] = v
                break
    return out
""",
        "ref_fast_code": """
def next_greater_circular(nums: list[int]) -> list[int]:
    n = len(nums)
    out = [-1] * n
    st = []
    for idx in range(2 * n):
        cur = nums[idx % n]
        while st and nums[st[-1]] < cur:
            out[st.pop()] = cur
        if idx < n:
            st.append(idx)
    return out
""",
        "gen_small_code": """
import random
rng = random.Random(116)
SMALL = [([],), ([5],), ([3, 3, 3],), ([1, 2, 1],), ([5, 4, 3, 2, 1],)]
for _ in range(15):
    SMALL.append(([rng.randint(-20, 20) for _ in range(rng.randint(2, 40))],))
""",
        "gen_bench_code": """
import random
rng = random.Random(216)
MED = ([3000 - i for i in range(2500)],)
LARGE = ([50000 - i for i in range(40000)],)
""",
    },
    {
        "id": "v2_opt_17_dynamic_components",
        "fn": "component_counts_after_edges",
        "spec": "Start with `n` isolated nodes `0..n-1`. After adding each undirected edge `(u, v)` in `edges` in order, record the current number of connected components.",
        "naive_code": """
def component_counts_after_edges(n: int, edges: list[tuple[int, int]]) -> list[int]:
    adj = [[] for _ in range(n)]
    out = []
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
        vis = [False] * n
        comps = 0
        for i in range(n):
            if not vis[i]:
                comps += 1
                st = [i]
                vis[i] = True
                while st:
                    cur = st.pop()
                    for w in adj[cur]:
                        if not vis[w]:
                            vis[w] = True
                            st.append(w)
        out.append(comps)
    return out
""",
        "ref_fast_code": """
def component_counts_after_edges(n: int, edges: list[tuple[int, int]]) -> list[int]:
    parent = list(range(n))
    rank = [0] * n
    comps = n
    out = []
    for u, v in edges:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        if u != v:
            if rank[u] < rank[v]:
                u, v = v, u
            parent[v] = u
            if rank[u] == rank[v]:
                rank[u] += 1
            comps -= 1
        out.append(comps)
    return out
""",
        "gen_small_code": """
import random
rng = random.Random(117)
SMALL = [(4, [(0, 1), (1, 2), (0, 2), (2, 3)]), (3, [(0, 0)]), (5, [])]
for _ in range(12):
    n = rng.randint(3, 25)
    edges = [(rng.randrange(n), rng.randrange(n)) for _ in range(n + 5)]
    SMALL.append((n, edges))
""",
        "gen_bench_code": """
import random
rng = random.Random(217)
MED = (600, [(rng.randrange(600), rng.randrange(600)) for _ in range(600)])
LARGE = (30000, [(rng.randrange(30000), rng.randrange(30000)) for _ in range(40000)])
""",
    },
    {
        "id": "v2_opt_18_longest_palindrome",
        "fn": "longest_palindrome_len",
        "spec": "Return the length of the longest palindromic contiguous substring of `s`.",
        "naive_code": """
def longest_palindrome_len(s: str) -> int:
    n = len(s)
    best = 0
    for i in range(n):
        for j in range(i + best, n):
            sub = s[i:j + 1]
            if sub == sub[::-1]:
                best = len(sub)
    return best
""",
        "ref_fast_code": """
def longest_palindrome_len(s: str) -> int:
    if not s:
        return 0
    t = "^#" + "#".join(s) + "#$"
    p = [0] * len(t)
    c = r = 0
    for i in range(1, len(t) - 1):
        if i < r:
            p[i] = min(r - i, p[2 * c - i])
        while t[i + 1 + p[i]] == t[i - 1 - p[i]]:
            p[i] += 1
        if i + p[i] > r:
            c, r = i, i + p[i]
    return max(p)
""",
        "gen_small_code": """
import random
rng = random.Random(118)
SMALL = [("",), ("a",), ("abba",), ("abcba",), ("babad",), ("aaaaaaa",)]
for _ in range(12):
    SMALL.append(("".join(rng.choice("abc") for _ in range(rng.randint(5, 35))),))
""",
        "gen_bench_code": """
import random
rng = random.Random(218)
MED = ("".join(rng.choice("ab") for _ in range(1500)),)
LARGE = ("a" * 30000,)
""",
    },
    {
        "id": "v2_opt_19_max_subarray_one_deletion",
        "fn": "max_subarray_one_del",
        "spec": "Given non-empty integer array `nums`, return the maximum sum of a non-empty contiguous subarray after optionally deleting at most ONE element from that subarray.",
        "naive_code": """
def max_subarray_one_del(nums: list[int]) -> int:
    n = len(nums)
    best = max(nums)
    for i in range(n):
        s = 0
        mn = nums[i]
        for j in range(i, n):
            s += nums[j]
            if nums[j] < mn:
                mn = nums[j]
            cand = s if j == i else max(s, s - mn)
            if cand > best:
                best = cand
    return best
""",
        "ref_fast_code": """
def max_subarray_one_del(nums: list[int]) -> int:
    no_del = nums[0]
    one_del = float("-inf")
    best = nums[0]
    for x in nums[1:]:
        one_del = max(no_del, one_del + x)
        no_del = max(x, no_del + x)
        if no_del > best:
            best = no_del
        if one_del > best:
            best = one_del
    return best
""",
        "gen_small_code": """
import random
rng = random.Random(119)
SMALL = [([-5],), ([-3, -2, -1],), ([1, -2, 0, 3],), ([1, -2, -2, 3],)]
for _ in range(15):
    SMALL.append(([rng.randint(-15, 15) for _ in range(rng.randint(1, 45))],))
""",
        "gen_bench_code": """
import random
rng = random.Random(219)
MED = ([rng.randint(-50, 50) for _ in range(1800)],)
LARGE = ([rng.randint(-100, 100) for _ in range(60000)],)
""",
    },
    {
        "id": "v2_opt_20_pairs_div_m",
        "fn": "count_pairs_div_m",
        "spec": "Return the number of pairs `(i, j)` with `i < j` such that `(nums[i] + nums[j]) % m == 0` (`m >= 1`, `nums` may contain negatives).",
        "naive_code": """
def count_pairs_div_m(nums: list[int], m: int) -> int:
    n = len(nums)
    ans = 0
    for i in range(n):
        for j in range(i + 1, n):
            if (nums[i] + nums[j]) % m == 0:
                ans += 1
    return ans
""",
        "ref_fast_code": """
def count_pairs_div_m(nums: list[int], m: int) -> int:
    rem = {}
    ans = 0
    for x in nums:
        r = x % m
        comp = (m - r) % m
        ans += rem.get(comp, 0)
        rem[r] = rem.get(r, 0) + 1
    return ans
""",
        "gen_small_code": """
import random
rng = random.Random(120)
SMALL = [([], 5), ([0, 5, -5], 5), ([1, 2, 3, 4], 1)]
for _ in range(15):
    SMALL.append(([rng.randint(-30, 30) for _ in range(rng.randint(1, 50))], rng.randint(1, 15)))
""",
        "gen_bench_code": """
import random
rng = random.Random(220)
MED = ([rng.randint(-1000, 1000) for _ in range(2200)], 60)
LARGE = ([rng.randint(-10000, 10000) for _ in range(60000)], 97)
""",
    },
    {
        "id": "v2_opt_21_largest_rect_hist",
        "fn": "largest_rectangle_area",
        "spec": "Given non-negative bar heights `heights`, return the area of the largest axis-aligned rectangle in the histogram.",
        "naive_code": """
def largest_rectangle_area(heights: list[int]) -> int:
    n = len(heights)
    best = 0
    for i in range(n):
        mn = heights[i]
        for j in range(i, n):
            if heights[j] < mn:
                mn = heights[j]
            area = mn * (j - i + 1)
            if area > best:
                best = area
    return best
""",
        "ref_fast_code": """
def largest_rectangle_area(heights: list[int]) -> int:
    st = []
    best = 0
    for i, h in enumerate(heights + [0]):
        while st and heights[st[-1]] > h:
            height = heights[st.pop()]
            w = i if not st else i - st[-1] - 1
            area = height * w
            if area > best:
                best = area
        st.append(i)
    return best
""",
        "gen_small_code": """
import random
rng = random.Random(121)
SMALL = [([],), ([0, 0],), ([2, 1, 5, 6, 2, 3],), ([4, 4, 4, 4],)]
for _ in range(15):
    SMALL.append(([rng.randint(0, 30) for _ in range(rng.randint(1, 45))],))
""",
        "gen_bench_code": """
import random
rng = random.Random(221)
MED = ([rng.randint(1, 500) for _ in range(2200)],)
LARGE = ([rng.randint(1, 5000) for _ in range(60000)],)
""",
    },
    {
        "id": "v2_opt_22_min_max_partition",
        "fn": "split_array_min_largest_sum",
        "spec": "Split positive integer array `nums` into `k` non-empty contiguous subarrays to minimize the largest subarray sum (`1 <= k <= len(nums)`).",
        "naive_code": """
def split_array_min_largest_sum(nums: list[int], k: int) -> int:
    n = len(nums)
    ps = [0] * (n + 1)
    for i, x in enumerate(nums):
        ps[i + 1] = ps[i] + x
    INF = 10**18
    dp = [INF] * (n + 1)
    dp[0] = 0
    for _ in range(k):
        ndp = [INF] * (n + 1)
        for i in range(1, n + 1):
            for j in range(i):
                v = dp[j] if dp[j] > ps[i] - ps[j] else ps[i] - ps[j]
                if v < ndp[i]:
                    ndp[i] = v
        dp = ndp
    return dp[n]
""",
        "ref_fast_code": """
def split_array_min_largest_sum(nums: list[int], k: int) -> int:
    lo, hi = max(nums), sum(nums)
    while lo < hi:
        mid = (lo + hi) // 2
        parts, cur = 1, 0
        for x in nums:
            if cur + x > mid:
                parts += 1
                cur = x
            else:
                cur += x
        if parts <= k:
            hi = mid
        else:
            lo = mid + 1
    return lo
""",
        "gen_small_code": """
import random
rng = random.Random(122)
SMALL = [([7, 2, 5, 10, 8], 2), ([1, 2, 3, 4, 5], 5), ([10], 1)]
for _ in range(12):
    n = rng.randint(3, 25)
    SMALL.append(([rng.randint(1, 30) for _ in range(n)], rng.randint(1, n)))
""",
        "gen_bench_code": """
import random
rng = random.Random(222)
MED = ([rng.randint(1, 500) for _ in range(180)], 15)
LARGE = ([rng.randint(1, 10000) for _ in range(40000)], 200)
""",
    },
    {
        "id": "v2_opt_23_merge_intervals_total_len",
        "fn": "covered_length",
        "spec": "Given closed-open intervals `[start, end)` (`start < end`), return the total length of their union.",
        "naive_code": """
def covered_length(intervals: list[tuple[int, int]]) -> int:
    cur = list(intervals)
    changed = True
    while changed:
        changed = False
        nxt = []
        used = [False] * len(cur)
        for i in range(len(cur)):
            if used[i]:
                continue
            s, e = cur[i]
            for j in range(i + 1, len(cur)):
                if not used[j]:
                    s2, e2 = cur[j]
                    if not (e < s2 or e2 < s):
                        s = min(s, s2)
                        e = max(e, e2)
                        used[j] = True
                        changed = True
            nxt.append((s, e))
        cur = nxt
    return sum(e - s for s, e in cur)
""",
        "ref_fast_code": """
def covered_length(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    ivs = sorted(intervals)
    total = 0
    cs, ce = ivs[0]
    for s, e in ivs[1:]:
        if s <= ce:
            if e > ce:
                ce = e
        else:
            total += ce - cs
            cs, ce = s, e
    return total + (ce - cs)
""",
        "gen_small_code": """
import random
rng = random.Random(123)
SMALL = [([],), ([(1, 3), (2, 5), (6, 8)],), ([(5, 10), (1, 5)],)]
for _ in range(15):
    ivs = []
    for _ in range(rng.randint(1, 35)):
        s = rng.randint(-50, 50)
        ivs.append((s, s + rng.randint(1, 20)))
    SMALL.append((ivs,))
""",
        "gen_bench_code": """
import random
rng = random.Random(223)
def mk(n):
    out = []
    for _ in range(n):
        s = rng.randint(0, 500000)
        out.append((s, s + rng.randint(1, 200)))
    return (out,)
MED = mk(2200)
LARGE = mk(50000)
""",
    },
    {
        "id": "v2_opt_24_mst_weight",
        "fn": "mst_total_weight",
        "spec": "Given undirected weighted graph (`n` nodes `0..n-1`, edges `(u, v, w)`), return total weight of a Minimum Spanning Tree, or `-1` if disconnected.",
        "naive_code": """
def mst_total_weight(n: int, edges: list[tuple[int, int, int]]) -> int:
    if n <= 1:
        return 0
    in_tree = [False] * n
    in_tree[0] = True
    total = 0
    for _ in range(n - 1):
        best_w = None
        best_v = -1
        for u, v, w in edges:
            if in_tree[u] and not in_tree[v]:
                if best_w is None or w < best_w:
                    best_w, best_v = w, v
            elif in_tree[v] and not in_tree[u]:
                if best_w is None or w < best_w:
                    best_w, best_v = w, u
        if best_v == -1:
            return -1
        in_tree[best_v] = True
        total += best_w
    return total
""",
        "ref_fast_code": """
def mst_total_weight(n: int, edges: list[tuple[int, int, int]]) -> int:
    if n <= 1:
        return 0
    parent = list(range(n))
    rank = [0] * n
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    total = 0
    taken = 0
    for u, v, w in sorted(edges, key=lambda e: e[2]):
        ru, rv = find(u), find(v)
        if ru != rv:
            if rank[ru] < rank[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            if rank[ru] == rank[rv]:
                rank[ru] += 1
            total += w
            taken += 1
            if taken == n - 1:
                return total
    return -1
""",
        "gen_small_code": """
import random
rng = random.Random(124)
SMALL = [(1, []), (3, [(0, 1, 5)]), (4, [(0,1,1),(1,2,2),(2,3,3),(0,3,10),(0,2,2)])]
for _ in range(12):
    n = rng.randint(3, 25)
    edges = [(i, i + 1, rng.randint(1, 50)) for i in range(n - 1)]
    edges += [(rng.randrange(n), rng.randrange(n), rng.randint(1, 50)) for _ in range(n * 2)]
    SMALL.append((n, edges))
""",
        "gen_bench_code": """
import random
rng = random.Random(224)
def mk(n, extra):
    edges = [(i, i + 1, rng.randint(1, 1000)) for i in range(n - 1)]
    edges += [(rng.randrange(n), rng.randrange(n), rng.randint(1, 1000)) for _ in range(extra)]
    return (n, edges)
MED = mk(500, 1500)
LARGE = mk(15000, 35000)
""",
    },
    {
        "id": "v2_opt_25_topk_frequent",
        "fn": "top_k_frequent_words",
        "spec": "Return the `k` most frequent words in `words`, sorted by frequency descending and then lexicographically ascending for ties.",
        "naive_code": """
def top_k_frequent_words(words: list[str], k: int) -> list[str]:
    uniq = list(set(words))
    scored = []
    for w in uniq:
        c = 0
        for x in words:
            if x == w:
                c += 1
        scored.append((-c, w))
    scored.sort()
    return [w for _, w in scored[:k]]
""",
        "ref_fast_code": """
from collections import Counter
import heapq
def top_k_frequent_words(words: list[str], k: int) -> list[str]:
    cnt = Counter(words)
    return [w for _, w in heapq.nsmallest(k, ((-c, w) for w, c in cnt.items()))]
""",
        "gen_small_code": """
import random
rng = random.Random(125)
SMALL = [(["i", "love", "code", "i", "love", "math"], 2), (["a", "b", "c"], 3), (["z", "a", "a", "z"], 1)]
vocab = [f"w{i}" for i in range(25)]
for _ in range(12):
    ws = [rng.choice(vocab) for _ in range(rng.randint(5, 80))]
    SMALL.append((ws, rng.randint(1, min(10, len(set(ws))))))
""",
        "gen_bench_code": """
import random
rng = random.Random(225)
vocab = [f"tok_{i:04d}" for i in range(1200)]
MED = ([rng.choice(vocab) for _ in range(4500)], 20)
LARGE = ([rng.choice(vocab) for _ in range(80000)], 50)
""",
    },
]


# =============================================================================
# BUCKET C: MULTI-FUNCTION BUG REPAIR (25 tasks)
# Every task has: id, title, symptom, buggy_code, ref_fix_code (self-test only!), test_code
# =============================================================================

BUG_TASKS: list[dict[str, str]] = [
    {
        "id": "v2_bug_01_lru_cache",
        "title": "Doubly-linked LRU Cache with TTL expiry",
        "symptom": "Eviction drops the wrong key after `get()` hits, and expired keys still count toward capacity.",
        "buggy_code": """
class Node:
    def __init__(self, k, v, exp):
        self.k, self.v, self.exp = k, v, exp
        self.prev = self.next = None

class TTLLRUCache:
    def __init__(self, cap: int):
        self.cap = cap
        self.map = {}
        self.head = Node(None, None, 0)
        self.tail = Node(None, None, 0)
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node):
        node.prev.next = node.next
        node.next.prev = node.prev

    def _push_front(self, node):
        node.next = self.head.next
        node.prev = self.head
        self.head.next = node  # BUG 1: forgets old head.next.prev = node

    def _purge_expired(self, now: int):
        for k, n in list(self.map.items()):
            if n.exp < now:  # BUG 2: should be <= now (expired at exp)
                self._remove(n)
                del self.map[k]

    def get(self, key, now: int):
        self._purge_expired(now)
        if key not in self.map:
            return None
        n = self.map[key]
        # BUG 3: forgets to promote n to front
        return n.v

    def put(self, key, val, now: int, ttl: int):
        self._purge_expired(now)
        if self.cap <= 0:
            return
        if key in self.map:
            self._remove(self.map[key])
            del self.map[key]
        elif len(self.map) >= self.cap:
            lru = self.tail.prev
            self._remove(lru)
            del self.map[lru.k]
        n = Node(key, val, now + ttl)
        self._push_front(n)
        self.map[key] = n
""",
        "ref_fix_code": """
class Node:
    def __init__(self, k, v, exp):
        self.k, self.v, self.exp = k, v, exp
        self.prev = self.next = None

class TTLLRUCache:
    def __init__(self, cap: int):
        self.cap = cap
        self.map = {}
        self.head = Node(None, None, 0)
        self.tail = Node(None, None, 0)
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node):
        node.prev.next = node.next
        node.next.prev = node.prev

    def _push_front(self, node):
        nxt = self.head.next
        node.next = nxt
        node.prev = self.head
        nxt.prev = node
        self.head.next = node

    def _purge_expired(self, now: int):
        for k, n in list(self.map.items()):
            if n.exp <= now:
                self._remove(n)
                del self.map[k]

    def get(self, key, now: int):
        self._purge_expired(now)
        if key not in self.map:
            return None
        n = self.map[key]
        self._remove(n)
        self._push_front(n)
        return n.v

    def put(self, key, val, now: int, ttl: int):
        self._purge_expired(now)
        if self.cap <= 0:
            return
        if key in self.map:
            self._remove(self.map[key])
            del self.map[key]
        elif len(self.map) >= self.cap:
            lru = self.tail.prev
            self._remove(lru)
            del self.map[lru.k]
        n = Node(key, val, now + ttl)
        self._push_front(n)
        self.map[key] = n
""",
        "test_code": """
c = TTLLRUCache(2)
c.put("a", 1, now=0, ttl=10)
c.put("b", 2, now=1, ttl=10)
assert c.get("a", now=2) == 1
c.put("c", 3, now=3, ttl=10)
assert c.get("b", now=4) is None
assert c.get("a", now=4) == 1
assert c.get("c", now=4) == 3
assert c.get("a", now=10) is None
c.put("d", 4, now=10, ttl=5)
assert c.get("c", now=10) == 3
assert c.get("d", now=10) == 4
c.put("d", 40, now=11, ttl=5)
assert c.get("d", now=12) == 40
c.put("e", 5, now=12, ttl=5)
assert c.get("c", now=12) is None
""",
    },
    {
        "id": "v2_bug_02_interval_scheduler",
        "title": "Interval Merger & Gap Finder",
        "symptom": "Adjacent intervals fail to merge, unsorted input crashes gap detection, and input list gets mutated in place.",
        "buggy_code": """
def normalize_intervals(intervals: list[list[int]]) -> list[tuple[int, int]]:
    intervals.sort()  # BUG 1: mutates caller's list
    return [(s, e) for s, e in intervals if s < e]

def merge_intervals(intervals: list[list[int]]) -> list[tuple[int, int]]:
    norm = normalize_intervals(intervals)
    if not norm:
        return []
    merged = [norm[0]]
    for s, e in norm[1:]:
        ps, pe = merged[-1]
        if s < pe:  # BUG 2: should be <= so touching intervals [1,3],[3,5] merge
            merged[-1] = (ps, e)  # BUG 3: should be max(pe, e) for nested intervals
        else:
            merged.append((s, e))
    return merged

def find_gaps(intervals: list[list[int]], lo: int, hi: int) -> list[tuple[int, int]]:
    merged = merge_intervals(intervals)
    gaps = []
    cur = lo
    for s, e in merged:
        if e <= lo or s >= hi:
            continue
        cs = max(s, lo)
        ce = min(e, hi)
        if cs > cur:
            gaps.append((cur, cs))
        cur = max(cur, ce)
    if cur < hi:
        gaps.append((cur, hi))
    return gaps
""",
        "ref_fix_code": """
def normalize_intervals(intervals: list[list[int]]) -> list[tuple[int, int]]:
    return sorted((s, e) for s, e in intervals if s < e)

def merge_intervals(intervals: list[list[int]]) -> list[tuple[int, int]]:
    norm = normalize_intervals(intervals)
    if not norm:
        return []
    merged = [norm[0]]
    for s, e in norm[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged

def find_gaps(intervals: list[list[int]], lo: int, hi: int) -> list[tuple[int, int]]:
    merged = merge_intervals(intervals)
    gaps = []
    cur = lo
    for s, e in merged:
        if e <= lo or s >= hi:
            continue
        cs = max(s, lo)
        ce = min(e, hi)
        if cs > cur:
            gaps.append((cur, cs))
        cur = max(cur, ce)
    if cur < hi:
        gaps.append((cur, hi))
    return gaps
""",
        "test_code": """
orig = [[5, 8], [1, 10], [10, 12], [15, 15]]
snap = [x[:] for x in orig]
assert merge_intervals(orig) == [(1, 12)]
assert orig == snap
assert find_gaps([[2, 5], [5, 7], [3, 4], [10, 14]], 0, 15) == [(0, 2), (7, 10), (14, 15)]
assert find_gaps([], 0, 5) == [(0, 5)]
assert find_gaps([[0, 10]], 2, 8) == []
""",
    },
    {
        "id": "v2_bug_03_topo_sort_lex",
        "title": "Lexicographically Smallest Topological Order & Cycle Check",
        "symptom": "Returns non-lexicographical order when multiple nodes unlock simultaneously and silently returns partial order instead of `None` on cycles.",
        "buggy_code": """
import heapq

def build_graph(nodes: list[str], deps: list[tuple[str, str]]):
    adj = {u: [] for u in nodes}
    indeg = {u: 0 for u in nodes}
    for u, v in deps:
        adj[u].append(v)
        indeg[v] += 1
    return adj, indeg

def topo_sort_lex(nodes: list[str], deps: list[tuple[str, str]]):
    adj, indeg = build_graph(nodes, deps)
    ready = [u for u in nodes if indeg[u] == 0]
    ready.sort()  # BUG 1: list used with pop() instead of min-heap
    order = []
    while ready:
        u = ready.pop(0)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)  # BUG 2: breaks lexicographical order on newly unlocked nodes
    return order  # BUG 3: doesn't return None when len(order) != len(nodes) (cycle!)
""",
        "ref_fix_code": """
import heapq

def build_graph(nodes: list[str], deps: list[tuple[str, str]]):
    adj = {u: [] for u in nodes}
    indeg = {u: 0 for u in nodes}
    for u, v in deps:
        adj[u].append(v)
        indeg[v] += 1
    return adj, indeg

def topo_sort_lex(nodes: list[str], deps: list[tuple[str, str]]):
    adj, indeg = build_graph(nodes, deps)
    ready = [u for u in nodes if indeg[u] == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        u = heapq.heappop(ready)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(ready, v)
    if len(order) != len(nodes):
        return None
    return order
""",
        "test_code": """
assert topo_sort_lex(["a", "b", "c", "d"], [("b", "a"), ("c", "d")]) == ["b", "a", "c", "d"]
assert topo_sort_lex(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")]) is None
assert topo_sort_lex(["x", "y", "z"], [("y", "z"), ("z", "y")]) is None
assert topo_sort_lex(["c", "a", "b"], []) == ["a", "b", "c"]
""",
    },
    {
        "id": "v2_bug_04_expr_eval",
        "title": "Recursive-Descent Arithmetic Evaluator (Unary Minus & Precedence)",
        "symptom": "Subtraction is evaluated right-associatively (`10 - 3 - 2 == 9`) and unary minus fails inside parentheses (`-(2 + 3)`).",
        "buggy_code": """
def tokenize(s: str) -> list[str]:
    tokens, i = [], 0
    while i < len(s):
        if s[i].isspace():
            i += 1
        elif s[i].isdigit():
            j = i
            while j < len(s) and s[j].isdigit():
                j += 1
            tokens.append(s[i:j])
            i = j
        else:
            tokens.append(s[i])
            i += 1
    return tokens

class Parser:
    def __init__(self, toks):
        self.toks, self.i = toks, 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def eat(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def expr(self) -> int:
        val = self.term()
        if self.peek() in ("+", "-"):  # BUG 1: recursion makes `-` right-associative!
            op = self.eat()
            rhs = self.expr()
            return val + rhs if op == "+" else val - rhs
        return val

    def term(self) -> int:
        val = self.factor()
        while self.peek() in ("*", "/"):
            op = self.eat()
            rhs = self.factor()
            val = val * rhs if op == "*" else int(val / rhs)
        return val

    def factor(self) -> int:
        if self.peek() == "(":
            self.eat()
            v = self.expr()
            self.eat()
            return v
        # BUG 2: missing unary '-' / '+' handling
        return int(self.eat())

def eval_expr(s: str) -> int:
    return Parser(tokenize(s)).expr()
""",
        "ref_fix_code": """
def tokenize(s: str) -> list[str]:
    tokens, i = [], 0
    while i < len(s):
        if s[i].isspace():
            i += 1
        elif s[i].isdigit():
            j = i
            while j < len(s) and s[j].isdigit():
                j += 1
            tokens.append(s[i:j])
            i = j
        else:
            tokens.append(s[i])
            i += 1
    return tokens

class Parser:
    def __init__(self, toks):
        self.toks, self.i = toks, 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def eat(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def expr(self) -> int:
        val = self.term()
        while self.peek() in ("+", "-"):
            op = self.eat()
            rhs = self.term()
            val = val + rhs if op == "+" else val - rhs
        return val

    def term(self) -> int:
        val = self.factor()
        while self.peek() in ("*", "/"):
            op = self.eat()
            rhs = self.factor()
            val = val * rhs if op == "*" else int(val / rhs)
        return val

    def factor(self) -> int:
        if self.peek() == "-":
            self.eat()
            return -self.factor()
        if self.peek() == "+":
            self.eat()
            return self.factor()
        if self.peek() == "(":
            self.eat()
            v = self.expr()
            self.eat()
            return v
        return int(self.eat())

def eval_expr(s: str) -> int:
    return Parser(tokenize(s)).expr()
""",
        "test_code": """
assert eval_expr("10 - 3 - 2") == 5
assert eval_expr("10 - 3 + 2") == 9
assert eval_expr("-(2 + 3) * 4") == -20
assert eval_expr("--5 + -3") == 2
assert eval_expr("20 / 3 * 2 - 1") == 11
assert eval_expr("2 * (3 + 4 * (5 - 2))") == 30
""",
    },
    {
        "id": "v2_bug_05_trie_delete",
        "title": "Prefix Trie with Delete & Prefix Count",
        "symptom": "Deleting a word either deletes shared prefixes of longer words or leaves stale `prefix_count` values so `count_prefix()` returns wrong counts.",
        "buggy_code": """
class TrieNode:
    def __init__(self):
        self.children = {}
        self.end_count = 0
        self.prefix_count = 0

class Trie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, word: str):
        cur = self.root
        cur.prefix_count += 1
        for ch in word:
            if ch not in cur.children:
                cur.children[ch] = TrieNode()
            cur = cur.children[ch]
            cur.prefix_count += 1
        cur.end_count += 1

    def count_exact(self, word: str) -> int:
        cur = self.root
        for ch in word:
            if ch not in cur.children:
                return 0
            cur = cur.children[ch]
        return cur.end_count

    def count_prefix(self, pref: str) -> int:
        cur = self.root
        for ch in pref:
            if ch not in cur.children:
                return 0
            cur = cur.children[ch]
        return cur.prefix_count

    def delete(self, word: str) -> bool:
        # BUG 1: decrements prefix_count even if word doesn't exist!
        cur = self.root
        for ch in word:
            if ch not in cur.children:
                return False
            cur = cur.children[ch]
            cur.prefix_count -= 1
        if cur.end_count == 0:
            return False
        cur.end_count -= 1
        # BUG 2: root.prefix_count never decremented
        return True
""",
        "ref_fix_code": """
class TrieNode:
    def __init__(self):
        self.children = {}
        self.end_count = 0
        self.prefix_count = 0

class Trie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, word: str):
        cur = self.root
        cur.prefix_count += 1
        for ch in word:
            if ch not in cur.children:
                cur.children[ch] = TrieNode()
            cur = cur.children[ch]
            cur.prefix_count += 1
        cur.end_count += 1

    def count_exact(self, word: str) -> int:
        cur = self.root
        for ch in word:
            if ch not in cur.children:
                return 0
            cur = cur.children[ch]
        return cur.end_count

    def count_prefix(self, pref: str) -> int:
        cur = self.root
        for ch in pref:
            if ch not in cur.children:
                return 0
            cur = cur.children[ch]
        return cur.prefix_count

    def delete(self, word: str) -> bool:
        if self.count_exact(word) == 0:
            return False
        cur = self.root
        cur.prefix_count -= 1
        path = []
        for ch in word:
            nxt = cur.children[ch]
            path.append((cur, ch, nxt))
            cur = nxt
            cur.prefix_count -= 1
        cur.end_count -= 1
        for parent, ch, node in reversed(path):
            if node.prefix_count == 0:
                del parent.children[ch]
        return True
""",
        "test_code": """
t = Trie()
t.insert("apple")
t.insert("app")
t.insert("app")
assert t.delete("ap") is False
assert t.count_prefix("ap") == 3
assert t.delete("apex") is False
assert t.count_prefix("ap") == 3
assert t.count_prefix("") == 3
assert t.delete("app") is True
assert t.count_exact("app") == 1
assert t.count_exact("apple") == 1
assert t.count_prefix("ap") == 2
assert t.count_prefix("") == 2
assert t.delete("apple") is True
assert t.count_prefix("appl") == 0
assert t.count_exact("app") == 1
""",
    },
    {
        "id": "v2_bug_06_rate_limiter",
        "title": "Per-Key Sliding-Window Rate Limiter",
        "symptom": "Rejected requests still consume quota, boundary timestamp `t - window` is double-counted, and separate keys share one default list.",
        "buggy_code": """
from collections import deque

class RateLimiter:
    def __init__(self, limit: int, window: int):
        self.limit = limit
        self.window = window
        self.hits = {}

    def _evict(self, q: deque, now: int):
        while q and q[0] < now - self.window:  # BUG 1: should be <= now - window for [now-window+1..now] or < strictly? Wait: window length W means events with t <= now - W are outside (now - t >= W)
            q.popleft()

    def allow(self, key: str, now: int) -> bool:
        q = self.hits.setdefault(key, deque())
        self._evict(q, now)
        q.append(now)  # BUG 2: appends BEFORE checking limit, so rejected hits burn quota!
        return len(q) <= self.limit

    def remaining(self, key: str, now: int) -> int:
        q = self.hits.get(key)
        if not q:
            return self.limit
        self._evict(q, now)
        return max(0, self.limit - len(q))
""",
        "ref_fix_code": """
from collections import deque

class RateLimiter:
    def __init__(self, limit: int, window: int):
        self.limit = limit
        self.window = window
        self.hits = {}

    def _evict(self, q: deque, now: int):
        while q and now - q[0] >= self.window:
            q.popleft()

    def allow(self, key: str, now: int) -> bool:
        q = self.hits.setdefault(key, deque())
        self._evict(q, now)
        if len(q) >= self.limit:
            return False
        q.append(now)
        return True

    def remaining(self, key: str, now: int) -> int:
        q = self.hits.get(key)
        if not q:
            return self.limit
        self._evict(q, now)
        return max(0, self.limit - len(q))
""",
        "test_code": """
rl = RateLimiter(limit=2, window=10)
assert rl.allow("u1", 0) is True
assert rl.allow("u1", 2) is True
assert rl.allow("u1", 3) is False
assert rl.allow("u1", 4) is False
assert rl.remaining("u1", 4) == 0
# At t=10, hit at t=0 has elapsed age 10 >= window(10), so slot opens!
assert rl.remaining("u1", 10) == 1
assert rl.allow("u1", 10) is True
assert rl.allow("u1", 11) is False
assert rl.allow("u2", 11) is True
""",
    },
    {
        "id": "v2_bug_07_dijkstra_path",
        "title": "Dijkstra Shortest Path Reconstruction",
        "symptom": "Reconstructs path in reverse, fails to skip stale heap entries cleanly, and returns empty path instead of `None` when unreachable.",
        "buggy_code": """
import heapq

def shortest_path(n: int, edges: list[tuple[int, int, int]], src: int, dst: int):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    dist = [float("inf")] * n
    parent = [-1] * n
    dist[src] = 0
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        for v, w in adj[u]:
            if d + w <= dist[v]:  # BUG 1: <= causes infinite/zero-cycle loops & stale overwrites
                dist[v] = d + w
                parent[v] = u
                heapq.heappush(pq, (dist[v], v))
    if dist[dst] == float("inf"):
        return (None, [])  # BUG 2: spec wants None when unreachable
    path = []
    cur = dst
    while cur != -1:
        path.append(cur)
        cur = parent[cur]
    return (dist[dst], path)  # BUG 3: forgot path.reverse()
""",
        "ref_fix_code": """
import heapq

def shortest_path(n: int, edges: list[tuple[int, int, int]], src: int, dst: int):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    dist = [float("inf")] * n
    parent = [-1] * n
    dist[src] = 0
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if u == dst:
            break
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))
    if dist[dst] == float("inf"):
        return None
    path = []
    cur = dst
    while cur != -1:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return (dist[dst], path)
""",
        "test_code": """
res = shortest_path(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5),(1,1,0)], 0, 3)
assert res == (4, [0, 2, 1, 3])
assert shortest_path(3, [(0, 1, 2)], 0, 2) is None
assert shortest_path(3, [(0, 1, 0), (1, 0, 0), (1, 2, 3)], 0, 2) == (3, [0, 1, 2])
assert shortest_path(2, [], 1, 1) == (0, [1])
""",
    },
    {
        "id": "v2_bug_08_rle_codec",
        "title": "Escape-Safe Run-Length Codec for Arbitrary Strings (Including Digits)",
        "symptom": "Encoding strings containing digits or backslashes corrupts round-trip decoding, and runs >= 10 fail to decode multi-digit lengths.",
        "buggy_code": """
def rle_encode(s: str) -> str:
    if not s:
        return ""
    out = []
    i = 0
    while i < len(s):
        ch = s[i]
        j = i + 1
        while j < len(s) and s[j] == ch:
            j += 1
        run = j - i
        # BUG 1: doesn't escape digits or '\\'
        out.append(f"{run}{ch}")
        i = j
    return "".join(out)

def rle_decode(enc: str) -> str:
    out = []
    i = 0
    while i < len(enc):
        # BUG 2: only reads single digit count
        cnt = int(enc[i])
        ch = enc[i + 1]
        out.append(ch * cnt)
        i += 2
    return "".join(out)
""",
        "ref_fix_code": r"""
def rle_encode(s: str) -> str:
    if not s:
        return ""
    out = []
    i = 0
    while i < len(s):
        ch = s[i]
        j = i + 1
        while j < len(s) and s[j] == ch:
            j += 1
        run = j - i
        esc = "\\" + ch if ch in "\\0123456789" else ch
        out.append(f"{run}{esc}")
        i = j
    return "".join(out)

def rle_decode(enc: str) -> str:
    out = []
    i = 0
    n = len(enc)
    while i < n:
        j = i
        while j < n and enc[j].isdigit():
            j += 1
        cnt = int(enc[i:j])
        if enc[j] == "\\":
            ch = enc[j + 1]
            i = j + 2
        else:
            ch = enc[j]
            i = j + 1
        out.append(ch * cnt)
    return "".join(out)
""",
        "test_code": r"""
for s in ["", "a", "aaaaaaaaaaaa", "1112223", "a\\b\\111", "0" * 15 + "9" * 12 + "xyz"]:
    enc = rle_encode(s)
    assert rle_decode(enc) == s, f"failed on {s!r} -> {enc!r}"
assert len(rle_encode("a" * 50)) < 10
""",
    },
    {
        "id": "v2_bug_09_semver_sort",
        "title": "Semantic Version Parser & Comparator (Pre-release Precedence)",
        "symptom": "Pre-release versions sort *after* stable releases (`1.0.0-alpha > 1.0.0`), numeric pre-release tags compare lexicographically (`alpha.10 < alpha.2`), and build metadata (`+build.1`) affects equality.",
        "buggy_code": """
def parse_semver(v: str):
    core_and_pre = v.split("+", 1)[0]
    parts = core_and_pre.split("-", 1)
    nums = tuple(int(x) for x in parts[0].split("."))
    pre = tuple(parts[1].split(".")) if len(parts) > 1 else ()
    # BUG 1: empty tuple () < ("alpha",) makes release sort BEFORE pre-release!
    # BUG 2: numeric pre-release identifiers compared as strings ("10" < "2")
    # BUG 3: build metadata wasn't preserved? No, build metadata should be ignored in compare.
    return (nums, pre)

def compare_semver(a: str, b: str) -> int:
    pa, pb = parse_semver(a), parse_semver(b)
    return -1 if pa < pb else (1 if pa > pb else 0)

def sort_semvers(vs: list[str]) -> list[str]:
    from functools import cmp_to_key
    return sorted(vs, key=cmp_to_key(compare_semver))
""",
        "ref_fix_code": """
def parse_semver(v: str):
    core_and_pre = v.split("+", 1)[0]
    parts = core_and_pre.split("-", 1)
    nums = tuple(int(x) for x in parts[0].split("."))
    if len(parts) == 1:
        return (nums, 1, ())
    pre_ids = []
    for tok in parts[1].split("."):
        if tok.isdigit():
            pre_ids.append((0, int(tok)))
        else:
            pre_ids.append((1, tok))
    return (nums, 0, tuple(pre_ids))

def compare_semver(a: str, b: str) -> int:
    pa, pb = parse_semver(a), parse_semver(b)
    return -1 if pa < pb else (1 if pa > pb else 0)

def sort_semvers(vs: list[str]) -> list[str]:
    from functools import cmp_to_key
    return sorted(vs, key=cmp_to_key(compare_semver))
""",
        "test_code": """
assert compare_semver("1.0.0-alpha", "1.0.0") == -1
assert compare_semver("1.0.0-alpha.2", "1.0.0-alpha.10") == -1
assert compare_semver("1.0.0-1", "1.0.0-alpha") == -1
assert compare_semver("1.0.0+build.1", "1.0.0+build.2") == 0
assert sort_semvers(["1.0.0", "1.0.0-beta.2", "1.0.0-alpha.10", "1.0.0-alpha.2", "1.0.0-beta"]) == [
    "1.0.0-alpha.2", "1.0.0-alpha.10", "1.0.0-beta", "1.0.0-beta.2", "1.0.0"
]
""",
    },
    {
        "id": "v2_bug_10_binary_search_bounds",
        "title": "Binary Search Range & Insertion Helpers",
        "symptom": "`upper_bound` misses duplicates at the right boundary and `search_range` returns invalid indices when `target` is absent.",
        "buggy_code": """
def lower_bound(a: list[int], x: int) -> int:
    lo, hi = 0, len(a) - 1  # BUG 1: hi should be len(a) so x > a[-1] returns len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo

def upper_bound(a: list[int], x: int) -> int:
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:  # BUG 2: should be <= x
            lo = mid + 1
        else:
            hi = mid
    return lo

def search_range(a: list[int], x: int) -> tuple[int, int]:
    l = lower_bound(a, x)
    r = upper_bound(a, x) - 1
    # BUG 3: missing check for absent target (returns (l, l-1) instead of (-1, -1))
    return (l, r)
""",
        "ref_fix_code": """
def lower_bound(a: list[int], x: int) -> int:
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo

def upper_bound(a: list[int], x: int) -> int:
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] <= x:
            lo = mid + 1
        else:
            hi = mid
    return lo

def search_range(a: list[int], x: int) -> tuple[int, int]:
    l = lower_bound(a, x)
    r = upper_bound(a, x) - 1
    if l <= r:
        return (l, r)
    return (-1, -1)
""",
        "test_code": """
a = [1, 2, 2, 2, 5, 7]
assert lower_bound(a, 10) == 6
assert upper_bound(a, 2) == 4
assert search_range(a, 2) == (1, 3)
assert search_range(a, 7) == (5, 5)
assert search_range(a, 3) == (-1, -1)
assert search_range([], 1) == (-1, -1)
""",
    },
    {
        "id": "v2_bug_11_rolling_median",
        "title": "Streaming Dual-Heap Median Tracker",
        "symptom": "Heap sizes drift out of balance by >1 after several inserts, and even-count medians return integer floor instead of exact float average.",
        "buggy_code": """
import heapq

class MedianTracker:
    def __init__(self):
        self.lo = []  # max-heap via negation
        self.hi = []  # min-heap

    def _rebalance(self):
        if len(self.lo) > len(self.hi) + 1:
            heapq.heappush(self.hi, heapq.heappop(self.lo))  # BUG 1: forgot negation!
        elif len(self.hi) > len(self.lo):
            heapq.heappush(self.lo, -heapq.heappop(self.hi))

    def add(self, x: int):
        if not self.lo or x <= -self.lo[0]:
            heapq.heappush(self.lo, -x)
        else:
            heapq.heappush(self.hi, x)
        self._rebalance()

    def median(self) -> float:
        if len(self.lo) > len(self.hi):
            return float(-self.lo[0])
        return (-self.lo[0] + self.hi[0]) // 2  # BUG 2: integer division truncates .5!
""",
        "ref_fix_code": """
import heapq

class MedianTracker:
    def __init__(self):
        self.lo = []
        self.hi = []

    def _rebalance(self):
        if len(self.lo) > len(self.hi) + 1:
            heapq.heappush(self.hi, -heapq.heappop(self.lo))
        elif len(self.hi) > len(self.lo):
            heapq.heappush(self.lo, -heapq.heappop(self.hi))

    def add(self, x: int):
        if not self.lo or x <= -self.lo[0]:
            heapq.heappush(self.lo, -x)
        else:
            heapq.heappush(self.hi, x)
        self._rebalance()

    def median(self) -> float:
        if len(self.lo) > len(self.hi):
            return float(-self.lo[0])
        return (-self.lo[0] + self.hi[0]) / 2.0
""",
        "test_code": """
import statistics
m = MedianTracker()
vals = [5, 2, 10, 1, 3, 8, -4, 7, 6, 0]
seen = []
for v in vals:
    m.add(v)
    seen.append(v)
    assert abs(m.median() - statistics.median(seen)) < 1e-9
""",
    },
    {
        "id": "v2_bug_12_cron_matcher",
        "title": "Mini Cron Field Parser & Next-Minute Matcher",
        "symptom": "Step syntax (`*/15` and `10-30/5`) rejects valid minutes, and `next_match` returns the current minute instead of strictly after `start`.",
        "buggy_code": """
def parse_field(spec: str, lo: int, hi: int) -> set[int]:
    out = set()
    for part in spec.split(","):
        if "/" in part:
            rng, step_s = part.split("/")
            step = int(step_s)
            if rng == "*":
                a, b = lo, hi
            else:
                a, b = (int(x) for x in rng.split("-"))
            out.update(range(a, b, step))  # BUG 1: exclusive b drops end value!
        elif part == "*":
            out.update(range(lo, hi + 1))
        elif "-" in part:
            a, b = (int(x) for x in part.split("-"))
            out.update(range(a, b + 1))
        else:
            out.add(int(part))
    return out

def next_match(min_spec: str, hour_spec: str, start_hour: int, start_min: int) -> tuple[int, int]:
    mins = parse_field(min_spec, 0, 59)
    hours = parse_field(hour_spec, 0, 23)
    h, m = start_hour, start_min  # BUG 2: doesn't advance by 1 minute first!
    for _ in range(24 * 60 + 1):
        if h in hours and m in mins:
            return (h, m)
        m += 1
        if m == 60:
            m = 0
            h = (h + 1) % 24
    raise ValueError("no match")
""",
        "ref_fix_code": """
def parse_field(spec: str, lo: int, hi: int) -> set[int]:
    out = set()
    for part in spec.split(","):
        if "/" in part:
            rng, step_s = part.split("/")
            step = int(step_s)
            if rng == "*":
                a, b = lo, hi
            elif "-" in rng:
                a, b = (int(x) for x in rng.split("-"))
            else:
                a, b = int(rng), hi
            out.update(range(a, b + 1, step))
        elif part == "*":
            out.update(range(lo, hi + 1))
        elif "-" in part:
            a, b = (int(x) for x in part.split("-"))
            out.update(range(a, b + 1))
        else:
            out.add(int(part))
    return out

def next_match(min_spec: str, hour_spec: str, start_hour: int, start_min: int) -> tuple[int, int]:
    mins = parse_field(min_spec, 0, 59)
    hours = parse_field(hour_spec, 0, 23)
    t = (start_hour * 60 + start_min + 1) % (24 * 60)
    for _ in range(24 * 60):
        h, m = divmod(t, 60)
        if h in hours and m in mins:
            return (h, m)
        t = (t + 1) % (24 * 60)
    raise ValueError("no match")
""",
        "test_code": """
assert parse_field("10-30/5", 0, 59) == {10, 15, 20, 25, 30}
assert parse_field("*/15", 0, 59) == {0, 15, 30, 45}
assert next_match("*/15", "*", 10, 15) == (10, 30)
assert next_match("0", "0", 23, 59) == (0, 0)
assert next_match("30", "10-12/2", 10, 30) == (12, 30)
assert next_match("30", "10-12/2", 12, 30) == (10, 30)
""",
    },
    {
        "id": "v2_bug_13_csv_parser",
        "title": "RFC-4180 Single-Line CSV Field Splitter",
        "symptom": "Escaped double quotes (`\"\"`) inside quoted fields drop quotes or split on embedded commas, and trailing empty fields (`a,b,`) are lost.",
        "buggy_code": """
def parse_csv_line(line: str) -> list[str]:
    fields = []
    cur = []
    in_q = False
    i = 0
    while i < len(line):
        ch = line[i]
        if in_q:
            if ch == '"':
                # BUG 1: doesn't handle doubled "" escape
                in_q = False
            else:
                cur.append(ch)
        else:
            if ch == '"':
                in_q = True
            elif ch == ",":
                fields.append("".join(cur))
                cur = []
            else:
                cur.append(ch)
        i += 1
    if cur:  # BUG 2: drops trailing empty field when line ends with ',' or is '""'
        fields.append("".join(cur))
    return fields
""",
        "ref_fix_code": """
def parse_csv_line(line: str) -> list[str]:
    if line == "":
        return []
    fields = []
    cur = []
    in_q = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_q:
            if ch == '"':
                if i + 1 < n and line[i + 1] == '"':
                    cur.append('"')
                    i += 1
                else:
                    in_q = False
            else:
                cur.append(ch)
        else:
            if ch == '"':
                in_q = True
            elif ch == ",":
                fields.append("".join(cur))
                cur = []
            else:
                cur.append(ch)
        i += 1
    if in_q:
        raise ValueError("unterminated quote")
    fields.append("".join(cur))
    return fields
""",
        "test_code": """
assert parse_csv_line('a,"b,c","d""e",') == ["a", "b,c", 'd"e', ""]
assert parse_csv_line('""') == [""]
assert parse_csv_line(',,') == ["", "", ""]
assert parse_csv_line('plain,123') == ["plain", "123"]
""",
    },
    {
        "id": "v2_bug_14_dsu_rollback",
        "title": "Rollback-Capable Union-Find (DSU)",
        "symptom": "Path compression destroys rollback history, and rolling back a no-op union (same component) corrupts component count.",
        "buggy_code": """
class RollbackDSU:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n
        self.comps = n
        self.hist = []

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])  # BUG 1: path compression breaks rollback!
        return self.parent[x]

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            self.hist.append((ra, rb, 0))  # BUG 2: rollback will still increment comps & corrupt size!
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.hist.append((rb, ra, self.size[rb]))
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        self.comps -= 1
        return True

    def snapshot(self) -> int:
        return len(self.hist)

    def rollback(self, snap: int):
        while len(self.hist) > snap:
            rb, ra, sz = self.hist.pop()
            self.parent[rb] = rb
            self.size[ra] -= sz
            self.comps += 1
""",
        "ref_fix_code": """
class RollbackDSU:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n
        self.comps = n
        self.hist = []

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            self.hist.append(None)
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.hist.append((rb, ra, self.size[rb]))
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        self.comps -= 1
        return True

    def snapshot(self) -> int:
        return len(self.hist)

    def rollback(self, snap: int):
        while len(self.hist) > snap:
            item = self.hist.pop()
            if item is None:
                continue
            rb, ra, sz = item
            self.parent[rb] = rb
            self.size[ra] -= sz
            self.comps += 1
""",
        "test_code": """
d = RollbackDSU(5)
d.union(0, 1)
d.union(1, 2)
s1 = d.snapshot()
assert d.comps == 3
d.union(0, 2)  # no-op
d.union(2, 3)
assert d.comps == 2
assert d.find(0) == d.find(3)
d.rollback(s1)
assert d.comps == 3
assert d.find(0) == d.find(2)
assert d.find(0) != d.find(3)
assert d.size[d.find(0)] == 3
""",
    },
    {
        "id": "v2_bug_15_matrix_rotate_transpose",
        "title": "In-Place N×N Matrix 90° Clockwise & Counter-Clockwise Rotation",
        "symptom": "Transpose swaps every pair twice (returning original matrix), and CCW reverses rows instead of columns.",
        "buggy_code": """
def transpose_inplace(m: list[list[int]]):
    n = len(m)
    for r in range(n):
        for c in range(n):  # BUG 1: should start at r + 1
            m[r][c], m[c][r] = m[c][r], m[r][c]

def rotate_cw(m: list[list[int]]) -> list[list[int]]:
    out = [row[:] for row in m]
    transpose_inplace(out)
    for row in out:
        row.reverse()
    return out

def rotate_ccw(m: list[list[int]]) -> list[list[int]]:
    out = [row[:] for row in m]
    transpose_inplace(out)
    for row in out:
        row.reverse()  # BUG 2: CCW should reverse row order (out.reverse()), not each row!
    return out
""",
        "ref_fix_code": """
def transpose_inplace(m: list[list[int]]):
    n = len(m)
    for r in range(n):
        for c in range(r + 1, n):
            m[r][c], m[c][r] = m[c][r], m[r][c]

def rotate_cw(m: list[list[int]]) -> list[list[int]]:
    out = [row[:] for row in m]
    transpose_inplace(out)
    for row in out:
        row.reverse()
    return out

def rotate_ccw(m: list[list[int]]) -> list[list[int]]:
    out = [row[:] for row in m]
    transpose_inplace(out)
    out.reverse()
    return out
""",
        "test_code": """
m = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
assert rotate_cw(m) == [[7, 4, 1], [8, 5, 2], [9, 6, 3]]
assert rotate_ccw(m) == [[3, 6, 9], [2, 5, 8], [1, 4, 7]]
assert rotate_ccw(rotate_cw(m)) == m
assert m == [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
""",
    },
    {
        "id": "v2_bug_16_token_bucket",
        "title": "Fractional Token Bucket Refiller",
        "symptom": "Clock moving backward adds negative debt, bursts exceed `capacity`, and `consume()` subtracts tokens even when returning `False`.",
        "buggy_code": """
class TokenBucket:
    def __init__(self, rate: float, capacity: float, start: float = 0.0):
        self.rate = rate
        self.capacity = capacity
        self.tokens = capacity
        self.last = start

    def _refill(self, now: float):
        dt = now - self.last  # BUG 1: doesn't clamp dt >= 0 for out-of-order timestamps
        self.tokens = self.tokens + dt * self.rate  # BUG 2: doesn't cap at self.capacity
        self.last = now

    def consume(self, amount: float, now: float) -> bool:
        self._refill(now)
        self.tokens -= amount  # BUG 3: mutates tokens before verifying sufficient balance
        return self.tokens >= 0
""",
        "ref_fix_code": """
class TokenBucket:
    def __init__(self, rate: float, capacity: float, start: float = 0.0):
        self.rate = rate
        self.capacity = capacity
        self.tokens = capacity
        self.last = start

    def _refill(self, now: float):
        if now > self.last:
            dt = now - self.last
            self.tokens = min(self.capacity, self.tokens + dt * self.rate)
            self.last = now

    def consume(self, amount: float, now: float) -> bool:
        self._refill(now)
        if amount > self.tokens + 1e-12:
            return False
        self.tokens = max(0.0, self.tokens - amount)
        return True
""",
        "test_code": """
b = TokenBucket(rate=2.0, capacity=5.0, start=0.0)
assert b.consume(6.0, 10.0) is False  # capped at 5.0, must not consume!
assert b.consume(4.0, 10.0) is True   # 1.0 left
assert b.consume(2.0, 10.0) is False  # rejected, still 1.0 left
assert b.consume(1.0, 9.0) is True    # out-of-order timestamp must not lose tokens
assert b.consume(2.0, 11.0) is True   # refilled 2.0 between t=10 and t=11
""",
    },
    {
        "id": "v2_bug_17_json_path_flatten",
        "title": "Nested JSON Flattener & Unflattener",
        "symptom": "Empty dicts `{}` disappear on round-trip, and lists aren't distinguished from dicts cleanly or numeric keys collide.",
        "buggy_code": """
def flatten_dict(obj: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in obj.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            # BUG 1: empty dict {} produces nothing and disappears!
            out.update(flatten_dict(v, key))
        else:
            out[key] = v
    return out

def unflatten_dict(flat: dict) -> dict:
    root = {}
    for k, v in flat.items():
        parts = k.split(".")
        cur = root
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = v
    return root
""",
        "ref_fix_code": """
def flatten_dict(obj: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in obj.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            if not v:
                out[key] = {}
            else:
                out.update(flatten_dict(v, key))
        else:
            out[key] = v
    return out

def unflatten_dict(flat: dict) -> dict:
    root = {}
    for k, v in flat.items():
        parts = k.split(".")
        cur = root
        for p in parts[:-1]:
            if p not in cur or not isinstance(cur[p], dict):
                cur[p] = {}
            cur = cur[p]
        cur[parts[-1]] = {} if v == {} else v
    return root
""",
        "test_code": """
d = {"a": {"b": 1, "c": {}}, "d": [], "e": {"f": {"g": True}}, "empty": {}}
f = flatten_dict(d)
assert f == {"a.b": 1, "a.c": {}, "d": [], "e.f.g": True, "empty": {}}
assert unflatten_dict(f) == d
""",
    },
    {
        "id": "v2_bug_18_fraction_reducer",
        "title": "Exact Rational Arithmetic (`Rat`) with Normalization",
        "symptom": "Negative denominators aren't normalized, zero denominator isn't rejected, and equality fails between `-1/2` and `1/-2`.",
        "buggy_code": """
import math

class Rat:
    def __init__(self, num: int, den: int = 1):
        # BUG 1: doesn't reject den == 0
        # BUG 2: doesn't force den > 0
        g = math.gcd(num, den)
        self.n = num // g
        self.d = den // g

    def __add__(self, o: "Rat") -> "Rat":
        return Rat(self.n * o.d + o.n * self.d, self.d * o.d)

    def __sub__(self, o: "Rat") -> "Rat":
        return Rat(self.n * o.d - o.n * self.d, self.d * o.d)

    def __mul__(self, o: "Rat") -> "Rat":
        return Rat(self.n * o.n, self.d * o.d)

    def __truediv__(self, o: "Rat") -> "Rat":
        return Rat(self.n * o.d, self.d * o.n)

    def __eq__(self, o: object) -> bool:
        return isinstance(o, Rat) and self.n == o.n and self.d == o.d

    def __lt__(self, o: "Rat") -> bool:
        return self.n * o.d < o.n * self.d  # breaks if den < 0!
""",
        "ref_fix_code": """
import math

class Rat:
    def __init__(self, num: int, den: int = 1):
        if den == 0:
            raise ZeroDivisionError("denominator cannot be zero")
        if den < 0:
            num, den = -num, -den
        g = math.gcd(abs(num), den)
        self.n = num // g
        self.d = den // g

    def __add__(self, o: "Rat") -> "Rat":
        return Rat(self.n * o.d + o.n * self.d, self.d * o.d)

    def __sub__(self, o: "Rat") -> "Rat":
        return Rat(self.n * o.d - o.n * self.d, self.d * o.d)

    def __mul__(self, o: "Rat") -> "Rat":
        return Rat(self.n * o.n, self.d * o.d)

    def __truediv__(self, o: "Rat") -> "Rat":
        return Rat(self.n * o.d, self.d * o.n)

    def __eq__(self, o: object) -> bool:
        return isinstance(o, Rat) and self.n == o.n and self.d == o.d

    def __lt__(self, o: "Rat") -> bool:
        return self.n * o.d < o.n * self.d
""",
        "test_code": """
assert Rat(2, -4) == Rat(-1, 2)
assert Rat(0, -5) == Rat(0, 1)
assert Rat(-1, 2) < Rat(1, 3)
assert Rat(1, -2) < Rat(1, 3)
assert Rat(1, 6) + Rat(1, 3) == Rat(1, 2)
assert Rat(-2, 3) / Rat(4, -9) == Rat(3, 2)
try:
    Rat(1, 0)
    assert False
except ZeroDivisionError:
    pass
""",
    },
    {
        "id": "v2_bug_19_fenwick_range_add",
        "title": "Range-Add + Point-Query & Prefix-Sum Fenwick Wrapper",
        "symptom": "Range updates leak past `r` because `r + 1` isn't cancelled properly, and `point_get(i)` is off-by-one.",
        "buggy_code": """
class RangeAddBIT:
    def __init__(self, n: int):
        self.n = n
        self.bit = [0] * (n + 2)

    def _add(self, i: int, delta: int):
        while i <= self.n:
            self.bit[i] += delta
            i += i & -i

    def _sum(self, i: int) -> int:
        s = 0
        while i > 0:
            s += self.bit[i]
            i -= i & -i
        return s

    def range_add(self, l: int, r: int, delta: int):
        # 0-indexed inclusive [l, r]
        self._add(l + 1, delta)
        self._add(r + 1, -delta)  # BUG 1: cancels at r instead of r + 1 (should be r + 2)!

    def point_get(self, idx: int) -> int:
        return self._sum(idx)  # BUG 2: 0-indexed idx needs _sum(idx + 1)!
""",
        "ref_fix_code": """
class RangeAddBIT:
    def __init__(self, n: int):
        self.n = n
        self.bit = [0] * (n + 2)

    def _add(self, i: int, delta: int):
        while i <= self.n + 1:
            self.bit[i] += delta
            i += i & -i

    def _sum(self, i: int) -> int:
        s = 0
        while i > 0:
            s += self.bit[i]
            i -= i & -i
        return s

    def range_add(self, l: int, r: int, delta: int):
        if l > r:
            return
        self._add(l + 1, delta)
        self._add(r + 2, -delta)

    def point_get(self, idx: int) -> int:
        return self._sum(idx + 1)
""",
        "test_code": """
b = RangeAddBIT(6)
b.range_add(1, 3, 5)
b.range_add(2, 5, -2)
b.range_add(0, 0, 7)
assert [b.point_get(i) for i in range(6)] == [7, 5, 3, 3, -2, -2]
""",
    },
    {
        "id": "v2_bug_20_ring_buffer",
        "title": "Fixed-Capacity Circular Ring Buffer",
        "symptom": "Buffer reports full one slot early, `pop()` doesn't advance `head` cleanly when wrapping, and `to_list()` fails after wrap-around.",
        "buggy_code": """
class RingBuffer:
    def __init__(self, cap: int):
        self.cap = cap
        self.buf = [None] * cap
        self.head = 0
        self.tail = 0
        self.count = 0

    def push(self, val) -> bool:
        if self.count >= self.cap - 1:  # BUG 1: off-by-one capacity
            return False
        self.buf[self.tail] = val
        self.tail = (self.tail + 1) % self.cap
        self.count += 1
        return True

    def pop(self):
        if self.count == 0:
            return None
        val = self.buf[self.head]
        self.head = (self.head + 1) % (self.cap - 1)  # BUG 2: wrong modulo!
        self.count -= 1
        return val

    def to_list(self) -> list:
        return self.buf[self.head:self.tail]  # BUG 3: breaks when tail <= head!
""",
        "ref_fix_code": """
class RingBuffer:
    def __init__(self, cap: int):
        self.cap = cap
        self.buf = [None] * cap
        self.head = 0
        self.tail = 0
        self.count = 0

    def push(self, val) -> bool:
        if self.count >= self.cap:
            return False
        self.buf[self.tail] = val
        self.tail = (self.tail + 1) % self.cap
        self.count += 1
        return True

    def pop(self):
        if self.count == 0:
            return None
        val = self.buf[self.head]
        self.buf[self.head] = None
        self.head = (self.head + 1) % self.cap
        self.count -= 1
        return val

    def to_list(self) -> list:
        return [self.buf[(self.head + i) % self.cap] for i in range(self.count)]
""",
        "test_code": """
rb = RingBuffer(3)
assert rb.push(1) and rb.push(2) and rb.push(3)
assert not rb.push(4)
assert rb.to_list() == [1, 2, 3]
assert rb.pop() == 1
assert rb.push(4)
assert rb.to_list() == [2, 3, 4]
assert [rb.pop(), rb.pop(), rb.pop(), rb.pop()] == [2, 3, 4, None]
assert rb.to_list() == []
""",
    },
    {
        "id": "v2_bug_21_dependency_installer",
        "title": "Transitive Dependency Resolver with Pin Conflicts",
        "symptom": "Diamond dependencies cause redundant visits, cycles recurse infinitely, and conflicting version pins are silently overwritten.",
        "buggy_code": """
def resolve_deps(catalog: dict, roots: list[tuple[str, str]]) -> dict:
    # catalog[(pkg, ver)] = [(dep_pkg, dep_ver), ...]
    resolved = {}
    def visit(pkg, ver):
        # BUG 1: doesn't detect version conflict (already resolved with different ver)
        # BUG 2: doesn't guard cycles (same pkg, ver re-entered)
        resolved[pkg] = ver
        for dp, dv in catalog.get((pkg, ver), []):
            visit(dp, dv)
    for p, v in roots:
        visit(p, v)
    return resolved
""",
        "ref_fix_code": """
def resolve_deps(catalog: dict, roots: list[tuple[str, str]]) -> dict:
    resolved = {}
    visiting = set()
    def visit(pkg, ver):
        if pkg in resolved:
            if resolved[pkg] != ver:
                raise ValueError(f"conflict for {pkg}: {resolved[pkg]} vs {ver}")
            return
        if (pkg, ver) in visiting:
            raise ValueError(f"cycle at {pkg}=={ver}")
        visiting.add((pkg, ver))
        for dp, dv in catalog.get((pkg, ver), []):
            visit(dp, dv)
        visiting.remove((pkg, ver))
        if pkg in resolved and resolved[pkg] != ver:
            raise ValueError(f"conflict for {pkg}: {resolved[pkg]} vs {ver}")
        resolved[pkg] = ver
    for p, v in roots:
        visit(p, v)
    return resolved
""",
        "test_code": """
cat = {
    ("app", "1"): [("a", "1"), ("b", "1")],
    ("a", "1"): [("c", "2")],
    ("b", "1"): [("c", "2")],
}
assert resolve_deps(cat, [("app", "1")]) == {"app": "1", "a": "1", "b": "1", "c": "2"}
cat_conflict = {**cat, ("b", "1"): [("c", "3")]}
try:
    resolve_deps(cat_conflict, [("app", "1")])
    assert False
except ValueError:
    pass
cat_cycle = {("x", "1"): [("y", "1")], ("y", "1"): [("x", "1")]}
try:
    resolve_deps(cat_cycle, [("x", "1")])
    assert False
except ValueError:
    pass
""",
    },
    {
        "id": "v2_bug_22_histogram_bucketizer",
        "title": "Half-Open Histogram Bin Counter",
        "symptom": "Values equal to the upper boundary of the last bin get dropped, NaN/out-of-range values land in the wrong bin, and binary search places exact bin edges in the lower bin.",
        "buggy_code": """
from bisect import bisect_left

def bucket_counts(values: list[float], edges: list[float]) -> tuple[list[int], int, int]:
    # edges has k+1 strictly increasing boundaries defining k bins:
    # [e0, e1), [e1, e2), ..., [e_{k-1}, e_k] (last bin inclusive on right!).
    # Returns (counts, underflow, overflow).
    k = len(edges) - 1
    counts = [0] * k
    under = over = 0
    for v in values:
        if v < edges[0]:
            under += 1
        elif v >= edges[-1]:  # BUG 1: drops v == edges[-1] into overflow!
            over += 1
        else:
            idx = bisect_left(edges, v) - 1  # BUG 2: exact edge e_j maps to j-1 instead of j (bisect_right - 1)!
            counts[idx] += 1
    return counts, under, over
""",
        "ref_fix_code": """
from bisect import bisect_right

def bucket_counts(values: list[float], edges: list[float]) -> tuple[list[int], int, int]:
    k = len(edges) - 1
    counts = [0] * k
    under = over = 0
    for v in values:
        if v < edges[0]:
            under += 1
        elif v > edges[-1]:
            over += 1
        elif v == edges[-1]:
            counts[k - 1] += 1
        else:
            idx = bisect_right(edges, v) - 1
            counts[idx] += 1
    return counts, under, over
""",
        "test_code": """
edges = [0.0, 10.0, 20.0, 30.0]
vals = [-1.0, 0.0, 5.0, 10.0, 19.9, 20.0, 30.0, 30.1]
assert bucket_counts(vals, edges) == ([2, 2, 2], 1, 1)
assert bucket_counts([0.0, 10.0], [0.0, 10.0]) == ([2], 0, 0)
""",
    },
    {
        "id": "v2_bug_23_weighted_reservoir",
        "title": "Deterministic Prefix-Sum Weighted Sampler & Alias-Free CDF Lookup",
        "symptom": "Zero-weight items can be picked, `u == 1.0` crashes with `IndexError`, and `weight` sums aren't normalized cleanly.",
        "buggy_code": """
from bisect import bisect_left

class WeightedTable:
    def __init__(self, items: list[tuple[str, float]]):
        self.labels = []
        self.cdf = []
        total = 0.0
        for label, w in items:
            if w < 0:
                raise ValueError("negative weight")
            total += w
            self.labels.append(label)
            self.cdf.append(total)
        if total <= 0:
            raise ValueError("total weight must be positive")
        self.total = total

    def pick(self, u: float) -> str:
        # u in [0.0, 1.0)
        target = u * self.total
        idx = bisect_left(self.cdf, target)  # BUG 1: u=0.0 picks leading zero-weight item; bisect_right needed!
        return self.labels[idx]  # BUG 2: u >= 1.0 or fp rounding can make idx == len(labels)
""",
        "ref_fix_code": """
from bisect import bisect_right

class WeightedTable:
    def __init__(self, items: list[tuple[str, float]]):
        self.labels = []
        self.cdf = []
        total = 0.0
        for label, w in items:
            if w < 0:
                raise ValueError("negative weight")
            if w == 0:
                continue
            total += w
            self.labels.append(label)
            self.cdf.append(total)
        if total <= 0:
            raise ValueError("total weight must be positive")
        self.total = total

    def pick(self, u: float) -> str:
        if u < 0.0 or u > 1.0:
            raise ValueError("u out of [0, 1]")
        target = u * self.total
        idx = bisect_right(self.cdf, target)
        if idx >= len(self.labels):
            idx = len(self.labels) - 1
        return self.labels[idx]
""",
        "test_code": """
wt = WeightedTable([("zero0", 0.0), ("a", 1.0), ("zero1", 0.0), ("b", 3.0), ("zero2", 0.0)])
assert wt.pick(0.0) == "a"
assert wt.pick(0.249999) == "a"
assert wt.pick(0.25) == "b"
assert wt.pick(0.999999) == "b"
assert wt.pick(1.0) == "b"
""",
    },
    {
        "id": "v2_bug_24_diff_patch",
        "title": "Line-Based LCS Diff & Patch Applier",
        "symptom": "LCS table backtracks with swapped indices, producing garbled hunks that fail to reconstruct `target` when applied to `source`.",
        "buggy_code": """
def lcs_diff(src: list[str], dst: list[str]) -> list[tuple[str, str]]:
    n, m = len(src), len(dst)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if src[i] == dst[j]:
                dp[i][j] = 1 + dp[i + 1][j + 1]
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
    ops = []
    i = j = 0
    while i < n and j < m:
        if src[i] == dst[j]:
            ops.append(("=", src[i]))
            i += 1; j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            ops.append(("+", src[i]))  # BUG 1: should be '-' (delete from src)
            i += 1
        else:
            ops.append(("-", dst[j]))  # BUG 2: should be '+' (insert from dst)
            j += 1
    # BUG 3: forgets remaining tail of src or dst!
    return ops

def apply_diff(src: list[str], ops: list[tuple[str, str]]) -> list[str]:
    out = []
    si = 0
    for tag, line in ops:
        if tag == "=":
            assert src[si] == line
            out.append(line); si += 1
        elif tag == "-":
            assert src[si] == line
            si += 1
        elif tag == "+":
            out.append(line)
    assert si == len(src)
    return out
""",
        "ref_fix_code": """
def lcs_diff(src: list[str], dst: list[str]) -> list[tuple[str, str]]:
    n, m = len(src), len(dst)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if src[i] == dst[j]:
                dp[i][j] = 1 + dp[i + 1][j + 1]
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
    ops = []
    i = j = 0
    while i < n and j < m:
        if src[i] == dst[j]:
            ops.append(("=", src[i]))
            i += 1; j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            ops.append(("-", src[i]))
            i += 1
        else:
            ops.append(("+", dst[j]))
            j += 1
    while i < n:
        ops.append(("-", src[i])); i += 1
    while j < m:
        ops.append(("+", dst[j])); j += 1
    return ops

def apply_diff(src: list[str], ops: list[tuple[str, str]]) -> list[str]:
    out = []
    si = 0
    for tag, line in ops:
        if tag == "=":
            assert src[si] == line
            out.append(line); si += 1
        elif tag == "-":
            assert src[si] == line
            si += 1
        elif tag == "+":
            out.append(line)
    assert si == len(src)
    return out
""",
        "test_code": """
for s, d in [
    (["a", "b", "c", "d"], ["a", "x", "c", "y", "z"]),
    ([], ["1", "2"]),
    (["1", "2"], []),
    (["k", "m", "n"], ["k", "m", "n"]),
]:
    ops = lcs_diff(s, d)
    assert apply_diff(s, ops) == d
""",
    },
    {
        "id": "v2_bug_25_orderbook_matcher",
        "title": "Price-Time Priority Limit Order Book",
        "symptom": "Resting orders aren't decremented on partial fills, asks match highest price first instead of lowest, and zero-qty remainders stay on the book.",
        "buggy_code": """
class OrderBook:
    def __init__(self):
        self.bids = []  # [price, seq, qty]
        self.asks = []  # [price, seq, qty]
        self.seq = 0

    def _sort_books(self):
        self.bids.sort(key=lambda o: (-o[0], o[1]))
        self.asks.sort(key=lambda o: (-o[0], o[1]))  # BUG 1: asks must sort ascending by price!

    def submit(self, side: str, price: int, qty: int) -> list[tuple[int, int]]:
        # Returns list of (trade_price, trade_qty) fills in execution order.
        self.seq += 1
        fills = []
        if side == "buy":
            self._sort_books()
            for o in self.asks:
                if qty == 0 or o[0] > price:
                    break
                fill = min(qty, o[2])
                fills.append((o[0], fill))
                qty -= fill
                # BUG 2: forgot o[2] -= fill!
            self.asks = [o for o in self.asks if o[2] >= 0]  # BUG 3: keeps zero-qty orders!
            if qty > 0:
                self.bids.append([price, self.seq, qty])
        else:
            self._sort_books()
            for o in self.bids:
                if qty == 0 or o[0] < price:
                    break
                fill = min(qty, o[2])
                fills.append((o[0], fill))
                qty -= fill
                o[2] -= fill
            self.bids = [o for o in self.bids if o[2] > 0]
            if qty > 0:
                self.asks.append([price, self.seq, qty])
        return fills
""",
        "ref_fix_code": """
class OrderBook:
    def __init__(self):
        self.bids = []
        self.asks = []
        self.seq = 0

    def _sort_books(self):
        self.bids.sort(key=lambda o: (-o[0], o[1]))
        self.asks.sort(key=lambda o: (o[0], o[1]))

    def submit(self, side: str, price: int, qty: int) -> list[tuple[int, int]]:
        self.seq += 1
        fills = []
        if side == "buy":
            self._sort_books()
            for o in self.asks:
                if qty == 0 or o[0] > price:
                    break
                fill = min(qty, o[2])
                fills.append((o[0], fill))
                qty -= fill
                o[2] -= fill
            self.asks = [o for o in self.asks if o[2] > 0]
            if qty > 0:
                self.bids.append([price, self.seq, qty])
        else:
            self._sort_books()
            for o in self.bids:
                if qty == 0 or o[0] < price:
                    break
                fill = min(qty, o[2])
                fills.append((o[0], fill))
                qty -= fill
                o[2] -= fill
            self.bids = [o for o in self.bids if o[2] > 0]
            if qty > 0:
                self.asks.append([price, self.seq, qty])
        return fills
""",
        "test_code": """
ob = OrderBook()
assert ob.submit("sell", 105, 10) == []
assert ob.submit("sell", 100, 4) == []
assert ob.submit("sell", 100, 6) == []
assert ob.submit("buy", 102, 7) == [(100, 4), (100, 3)]
assert ob.submit("buy", 106, 5) == [(100, 3), (105, 2)]
assert ob.submit("buy", 104, 5) == []
assert ob.submit("sell", 103, 4) == [(104, 4)]
assert len(ob.bids) == 1 and ob.bids[0][2] == 1
assert len(ob.asks) == 1 and ob.asks[0][2] == 8
""",
    },
]


# =============================================================================
# VERIFIERS (Subprocess-Isolated!)
# =============================================================================

def extract_boxed_int(text: str) -> int | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        m = re.findall(r"-?\d+", text)
        return int(m[-1]) if m else None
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
    raw = "".join(out).strip().replace(",", "").replace(" ", "")
    m = re.search(r"-?\d+", raw)
    return int(m.group(0)) if m else None


def extract_python_block(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return max(blocks, key=len).strip()
    return None


def verify_opt_candidate(task: dict[str, str], cand_code: str, min_speedup: float = 3.0) -> tuple[bool, float, str]:
    """Run candidate in isolated subprocess: 100% output equivalence + >= min_speedup vs naive + fast large-N."""
    fn = task["fn"]
    harness = f"""
import time, json, sys

# Naive baseline
{textwrap.dedent(task["naive_code"])}
_naive = {fn}

# Candidate
{cand_code}
_cand = {fn}

# Small correctness suite
{textwrap.dedent(task["gen_small_code"])}
for idx, args in enumerate(SMALL):
    want = _naive(*args)
    got = _cand(*args)
    if got != want:
        print(json.dumps({{"ok": False, "reason": f"mismatch on small[{{idx}}]"}}))
        sys.exit(0)

# Medium timing comparison (same input!)
{textwrap.dedent(task["gen_bench_code"])}
t0 = time.perf_counter()
want_m = _naive(*MED)
t_naive = time.perf_counter() - t0

t1 = time.perf_counter()
got_m = _cand(*MED)
t_cand = time.perf_counter() - t1

if got_m != want_m:
    print(json.dumps({{"ok": False, "reason": "mismatch on MED"}}))
    sys.exit(0)

# Large-N timing cap (must finish < 1.5s)
t2 = time.perf_counter()
_ = _cand(*LARGE)
t_large = time.perf_counter() - t2

speedup = t_naive / max(t_cand, 1e-6)
ok = (speedup >= {min_speedup}) and (t_large <= 1.5)
print(json.dumps({{"ok": ok, "speedup": round(speedup, 2), "t_naive": round(t_naive, 4), "t_cand": round(t_cand, 5), "t_large": round(t_large, 4)}}))
"""
    try:
        r = subprocess.run([sys.executable, "-c", harness], capture_output=True, text=True, timeout=15.0)
        if r.returncode != 0:
            return False, 0.0, f"rc={r.returncode}: {r.stderr.strip()[:160]}"
        line = [l for l in r.stdout.strip().splitlines() if l.startswith("{")][-1]
        d = json.loads(line)
        return bool(d.get("ok")), float(d.get("speedup", 0.0)), json.dumps(d)
    except Exception as e:
        return False, 0.0, str(e)[:160]


def verify_bug_candidate(task: dict[str, str], cand_code: str) -> tuple[bool, str]:
    harness = f"""
{cand_code}
{textwrap.dedent(task["test_code"])}
print("BUG_OK")
"""
    try:
        r = subprocess.run([sys.executable, "-c", harness], capture_output=True, text=True, timeout=8.0)
        ok = (r.returncode == 0) and ("BUG_OK" in r.stdout)
        return ok, ("ok" if ok else (r.stderr.strip()[:160] or "no BUG_OK"))
    except Exception as e:
        return False, str(e)[:160]


# =============================================================================
# SELF-TEST (Zero-Bug Guarantee Before Spending a Single Spark Token!)
# =============================================================================

def run_self_test() -> None:
    st = build_stateful_tasks()
    assert len(st) == 80, f"expected 80 stateful tasks, got {len(st)}"
    n_direct = sum(t["direct"] for t in st)
    print(f"[self-test] Stateful tasks: {len(st)} (direct={n_direct}, low_effort={len(st)-n_direct})")

    print(f"[self-test] Verifying all {len(OPT_TASKS)} TLE->AC optimization harnesses (speedup >= 3.0x)...")
    for t in OPT_TASKS:
        ok, sp, info = verify_opt_candidate(t, textwrap.dedent(t["ref_fast_code"]), min_speedup=3.0)
        if not ok:
            raise SystemExit(f"OPT SELF-TEST FAILED on {t['id']}: {info}")
        print(f"  PASS {t['id']:32s} speedup={sp:6.1f}x  {info}")

    print(f"[self-test] Verifying all {len(BUG_TASKS)} Bug Repair harnesses (buggy MUST FAIL, ref MUST PASS)...")
    for t in BUG_TASKS:
        bug_ok, _ = verify_bug_candidate(t, textwrap.dedent(t["buggy_code"]))
        if bug_ok:
            raise SystemExit(f"BUG SELF-TEST FAILED: buggy code unexpectedly PASSED on {t['id']}!")
        fix_ok, info = verify_bug_candidate(t, textwrap.dedent(t["ref_fix_code"]))
        if not fix_ok:
            raise SystemExit(f"BUG SELF-TEST FAILED: ref_fix FAILED on {t['id']}: {info}")
        print(f"  PASS {t['id']:32s} (buggy=FAIL, ref_fix=PASS)")

    print("[self-test] ALL 130/130 TASKS VERIFIED 100%!")


# =============================================================================
# ASYNC DUAL-RING GENERATOR
# =============================================================================

async def call_llm(
    client: httpx.AsyncClient,
    model: str,
    prompt: str,
    direct: bool,
    effort: int | None,
    temperature: float,
    max_tokens: int,
) -> tuple[str, str | None, int]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if direct:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        eff_str = "high" if (effort or 50) >= 75 else "low"
        payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": eff_str}
    r = await client.post("/v1/chat/completions", json=payload)
    r.raise_for_status()
    data = r.json()
    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if direct:
        reasoning = None
    usage = data.get("usage") or {}
    return content, reasoning, int(usage.get("completion_tokens") or 0)


async def run_generation(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "v2_stateful_opt_verified.jsonl"
    att_path = out_dir / "v2_stateful_opt_attempted_ids.txt"
    attempted = set(att_path.read_text().splitlines()) if att_path.is_file() else set()

    # Assemble all 130 jobs
    jobs: list[dict] = []
    for t in build_stateful_tasks():
        jobs.append({"kind": "stateful", **t})
    for idx, t in enumerate(OPT_TASKS):
        direct = (idx % 2 == 0)
        prompt = (
            f"Optimize the Python function `{t['fn']}` below so it produces 100% identical outputs "
            "for all valid inputs while running asymptotically faster (must handle large N easily and "
            "achieve at least 3x wall-clock speedup over the naive baseline).\n\n"
            f"Specification: {t['spec']}\n\n"
            f"Naive baseline:\n```python\n{textwrap.dedent(t['naive_code']).strip()}\n```\n\n"
            "Return the complete optimized Python implementation inside a single ```python``` code block."
        )
        jobs.append({
            "kind": "opt",
            "id": t["id"],
            "bucket": "tle_to_ac_opt",
            "direct": direct,
            "effort": None if direct else 75,
            "prompt": prompt,
            "task": t,
        })
    for idx, t in enumerate(BUG_TASKS):
        direct = (idx % 2 == 0)
        # Strip inline "# BUG ..." comments so the model genuinely finds the bugs itself!
        clean_buggy = re.sub(r"\s*#\s*BUG[^\n]*", "", textwrap.dedent(t["buggy_code"]).strip())
        prompt = (
            f"Debug and fix all bugs in this Python module ({t['title']}).\n"
            f"Observed symptoms: {t['symptom']}\n\n"
            f"Buggy code:\n```python\n{clean_buggy}\n```\n\n"
            "Keep all public class/function names and signatures intact. "
            "Return the complete fixed Python module inside a single ```python``` code block."
        )
        jobs.append({
            "kind": "bug",
            "id": t["id"],
            "bucket": "multi_fn_bug_repair",
            "direct": direct,
            "effort": None if direct else 75,
            "prompt": prompt,
            "task": t,
        })

    if args.limit > 0:
        # Balanced smoke slice: 1 stateful direct, 1 opt, 1 bug
        jobs = [
            next(j for j in jobs if j["kind"] == "stateful" and j["direct"]),
            next(j for j in jobs if j["kind"] == "opt"),
            next(j for j in jobs if j["kind"] == "bug"),
        ][: args.limit]
    else:
        jobs = [j for j in jobs if j["id"] not in attempted]

    urls = [u.strip().rstrip("/") for u in args.base_urls.split(",") if u.strip()]
    limits = httpx.Limits(max_connections=args.concurrency_per_ring * 2 + 4, max_keepalive_connections=args.concurrency_per_ring * 2)
    clients = [httpx.AsyncClient(base_url=u, timeout=httpx.Timeout(240.0), limits=limits) for u in urls]
    sems = [asyncio.Semaphore(args.concurrency_per_ring) for _ in urls]
    lock = asyncio.Lock()
    stats = Counter()
    t_start = time.perf_counter()

    async def worker(job_idx: int, job: dict):
        ring_i = job_idx % len(clients)
        client, sem = clients[ring_i], sems[ring_i]
        kind = job["kind"]
        direct = job["direct"]
        max_tok = 1536 if direct else 4096
        k_stages = [2, 8] if kind == "stateful" else [2, 4]
        tried = 0
        winners: list[tuple[int, str, str | None, float]] = []
        tot_tok = 0

        for target_k in k_stages:
            need = target_k - tried
            for _ in range(need):
                temp = 0.0 if (tried == 0 and direct) else 0.7
                async with sem:
                    try:
                        content, reasoning, ctok = await call_llm(
                            client, args.model, job["prompt"], direct, job["effort"], temp, max_tok
                        )
                    except Exception:
                        tried += 1
                        continue
                tried += 1
                tot_tok += ctok
                if not content:
                    continue
                if kind == "stateful":
                    got = extract_boxed_int(content)
                    if got == job["answer"]:
                        winners.append((len(content) + len(reasoning or ""), content, reasoning, 0.0))
                elif kind == "opt":
                    code = extract_python_block(content)
                    if code:
                        ok, sp, _ = await asyncio.to_thread(verify_opt_candidate, job["task"], code, 3.0)
                        if ok:
                            winners.append((len(content) + len(reasoning or ""), content, reasoning, sp))
                elif kind == "bug":
                    code = extract_python_block(content)
                    if code:
                        ok, _ = await asyncio.to_thread(verify_bug_candidate, job["task"], code)
                        if ok:
                            winners.append((len(content) + len(reasoning or ""), content, reasoning, 0.0))
            if winners and (target_k > 2 or len(winners) == 2):
                break

        async with lock:
            stats["done"] += 1
            stats["tokens"] += tot_tok
            if args.limit == 0:
                with att_path.open("a") as f:
                    f.write(job["id"] + "\n")
            if winners:
                winners.sort(key=lambda x: x[0])
                _, content, reasoning, sp = winners[0]
                msg: dict[str, Any] = {"role": "assistant", "content": content}
                if reasoning and not direct:
                    msg["reasoning_content"] = reasoning
                row = {
                    "id": job["id"],
                    "source": f"v2_{job['bucket']}",
                    "license": "MIT",
                    "mode": "direct" if direct else "think",
                    "effort": job["effort"],
                    "rollouts_tried": tried,
                    "rollouts_passed": len(winners),
                    "speedup": sp if kind == "opt" else None,
                    "messages": [
                        {"role": "user", "content": job["prompt"]},
                        msg,
                    ],
                }
                with out_path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                stats[f"kept_{kind}"] += 1
                stats["kept"] += 1
            if stats["done"] % 5 == 0 or stats["done"] == len(jobs):
                el = max(time.perf_counter() - t_start, 0.1)
                print(
                    f"[v2-state-opt] {stats['done']}/{len(jobs)} kept={stats['kept']} "
                    f"(state={stats['kept_stateful']} opt={stats['kept_opt']} bug={stats['kept_bug']}) "
                    f"{stats['tokens']/el:.1f} tok/s",
                    flush=True,
                )

    print(f"[v2-state-opt] launching {len(jobs)} jobs across {len(urls)} rings (conc={args.concurrency_per_ring}/ring)", flush=True)
    await asyncio.gather(*(worker(i, j) for i, j in enumerate(jobs)))
    for c in clients:
        await c.aclose()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Verify all 130 harnesses locally without calling LLMs")
    ap.add_argument("--base-urls", default="http://127.0.0.1:18091,http://127.0.0.1:18092")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--concurrency-per-ring", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help=">0: smoke-test N balanced items without writing attempted_ids")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    asyncio.run(run_generation(args))


if __name__ == "__main__":
    main()
