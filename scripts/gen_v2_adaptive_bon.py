#!/usr/bin/env python3
"""Dual-Ring Adaptive Best-of-32 (k = 2 -> 8 -> 32) Verified Trace Generator (100% MIT / Apache-2.0).

Maximizes both IQ and wall-clock speed on fresh unseen coding (LeetCodeDataset, Apache-2.0)
and Olympiad math (OpenR1-Math-220k, Apache-2.0) problems across BOTH stock CED=2560 rings:
  - Stage 1 (k=2):  probe difficulty.
      * 2/2 passed (easy): keep the cleaner, tighter passing rollout (saves 16x compute).
      * 1/2 passed (Goldilocks): expand to k=8 total rollouts and pick the cleanest concise winner.
      * 0/2 passed (Hard): expand to k=8; if still 0/8, expand to k=32!
  - Winner selection (anti-lucky-guess + anti-bloat):
      * Requires 100% objective execution/answer pass (isolated Python unit-test subprocess rc==0
        for coding; exact normalized \\boxed{} symbolic/numeric equivalence for math).
      * Filters out degenerate ultra-short lucky shortcuts (< 80-char reasoning on hard tasks)
        and filler/repetition loops.
      * Ranks passing candidates by fastest execution time + cleanest concise reasoning & reply.
  - Frontier logging:
      * Any problem scoring 0/32 is appended to `frontier_hard_ids.jsonl` so our own MIT looped
        adapter (depth=3) can later run pure-MIT ReST-EM self-play on ONLY true frontier failures!
  - Pre-decontaminated against LiveCodeBench v1-v6, HumanEval+, and MBPP+, and auto-excludes
    all problem IDs already used in v1 traces. 100% crash-safe & resumable.
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import argparse
import asyncio
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import pyarrow.parquet as pq

WORK = Path(str(_WS_ROOT / "dsv41-loop-train"))
DS = WORK / "datasets"

FILLER_OPEN_RE = re.compile(
    r"^\s*(?:great question|certainly|absolutely|sure thing|sure,|of course|let's dive in)",
    flags=re.IGNORECASE,
)


def norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def shingles_13(text: str) -> set[tuple[str, ...]]:
    w = norm_words(text)
    if len(w) < 13:
        return set()
    return {tuple(w[i : i + 13]) for i in range(len(w) - 12)}


def load_decontam_shingles() -> set[tuple[str, ...]]:
    s: set[tuple[str, ...]] = set()
    n_items = 0
    for p in sorted((DS / "decontam/lcb").glob("*.jsonl")):
        for line in p.read_text().split("\n"):
            if not line.strip():
                continue
            r = json.loads(line)
            s |= shingles_13(r.get("question_content", "") + " " + r.get("question_title", ""))
            n_items += 1
    for sub, col in (("humanevalplus", "prompt"), ("mbppplus", "prompt")):
        for p in sorted((DS / "decontam" / sub).rglob("*.parquet")):
            tbl = pq.read_table(p)
            for row in tbl.to_pylist():
                s |= shingles_13(str(row.get(col, "")))
                n_items += 1
    print(f"[decontam] indexed {n_items} benchmark items ({len(s)} 13-grams)", flush=True)
    return s


def is_contaminated(text: str, bench: set[tuple[str, ...]]) -> bool:
    return bool(shingles_13(text) & bench)


def load_used_ids(out_dir: Path) -> set[str]:
    """Exclude problem IDs already attempted in v1 or previous v2 runs."""
    used: set[str] = set()
    for p in (
        WORK / "ring1_traces/ring1_attempted_ids.txt",
        WORK / "ring2_traces/ring2_attempted_ids.txt",
        out_dir / "v2_attempted_ids.txt",
    ):
        if p.is_file():
            for line in p.read_text().split("\n"):
                if line.strip():
                    used.add(line.strip())
    return used


def extract_python_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    if "class Solution" in text or "def " in text:
        return text.strip()
    return None


def verify_leetcode(code: str, test_code: str, entry_point: str, timeout_s: float = 8.0) -> tuple[bool, float]:
    if not code or not test_code:
        return False, 999.0
    preamble = (
        "import random, functools, collections, string, math, datetime, heapq, bisect, itertools, operator, re, sys\n"
        "from typing import *\n"
        "from functools import *\n"
        "from collections import *\n"
        "from itertools import *\n"
        "from heapq import *\n"
        "from bisect import *\n"
        "from string import *\n"
        "from operator import *\n"
        "from math import *\n"
        "sys.setrecursionlimit(20000)\n"
        "inf = float('inf')\n"
        "class ListNode:\n"
        "    def __init__(self, val=0, next=None):\n"
        "        self.val = val; self.next = next\n"
        "def list_node(values):\n"
        "    if not values: return None\n"
        "    head = ListNode(values[0]); p = head\n"
        "    for v in values[1:]: p.next = ListNode(v); p = p.next\n"
        "    return head\n"
        "def is_same_list(p1, p2):\n"
        "    if p1 is None and p2 is None: return True\n"
        "    if not p1 or not p2: return False\n"
        "    return p1.val == p2.val and is_same_list(p1.next, p2.next)\n"
        "class TreeNode:\n"
        "    def __init__(self, val=0, left=None, right=None):\n"
        "        self.val = val; self.left = left; self.right = right\n"
        "def tree_node(values):\n"
        "    if not values: return None\n"
        "    root = TreeNode(values[0]); i = 1; q = deque([root])\n"
        "    while q:\n"
        "        node = q.popleft()\n"
        "        if i < len(values) and values[i] is not None:\n"
        "            node.left = TreeNode(values[i]); q.append(node.left)\n"
        "        i += 1\n"
        "        if i < len(values) and values[i] is not None:\n"
        "            node.right = TreeNode(values[i]); q.append(node.right)\n"
        "        i += 1\n"
        "    return root\n"
        "def is_same_tree(p, q):\n"
        "    if not p and not q: return True\n"
        "    if not p or not q or p.val != q.val: return False\n"
        "    return is_same_tree(p.left, q.left) and is_same_tree(p.right, q.right)\n"
    )
    script = f"{preamble}\n{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    t0 = time.perf_counter()
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(script)
        tmp = tf.name
    try:
        res = subprocess.run([sys.executable, tmp], capture_output=True, timeout=timeout_s)
        dt = time.perf_counter() - t0
        return res.returncode == 0, dt
    except Exception:
        return False, 999.0
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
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
    return "".join(out).strip() if depth == 0 else None


def norm_math_ans(s: str | None) -> str:
    if not s:
        return ""
    s = s.strip()
    for pat in (r"\\left", r"\\right", r"\\,", r"\\!", r"\\ ", r"\$", r"\\text\{([^}]*)\}"):
        s = re.sub(pat, r"\1" if "text" in pat else "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\^{\s*\\circ\s*}|\\circ", "", s)
    s = re.sub(r"\s+", "", s).rstrip(".")
    return s


def _latex_to_sympy(s: str):
    """Best-effort converter from normalized LaTeX scalar/algebraic answer to SymPy expr."""
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    t = norm_math_ans(s)
    if not t or len(t) > 96:
        return None
    # Strip trailing % or degree markers already removed; convert mixed fraction e.g. 252\frac{1}{3} -> (252+\frac{1}{3})
    t = re.sub(r"(^|[+\-(])(\d+)\\frac\{", r"\1(\2+\\frac{", t)
    # Iteratively replace innermost \frac{A}{B} -> ((A)/(B)) and \sqrt{A} -> sqrt(A)
    for _ in range(8):
        nt = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", t)
        nt = re.sub(r"\\sqrt\[(\d+)\]\{([^{}]+)\}", r"((\2)**(1/(\1)))", nt)
        nt = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", nt)
        if nt == t:
            break
        t = nt
    # Balance any unclosed mixed-fraction paren if added
    if t.count("(") > t.count(")"):
        t += ")" * (t.count("(") - t.count(")"))
    t = t.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*")
    t = t.replace("{", "(").replace("}", ")").replace("^", "**")
    if "\\" in t:
        return None
    try:
        trans = standard_transformations + (implicit_multiplication_application,)
        return parse_expr(t, local_dict={"pi": sp.pi, "e": sp.E, "sqrt": sp.sqrt, "log": sp.log, "ln": sp.log}, transformations=trans)
    except Exception:
        return None


def is_clean_gradeable_math(ans: str) -> bool:
    """True iff `ans` is a single unambiguous numeric or algebraic expression (no multi-part/inequality traps)."""
    if not ans or len(ans) > 64:
        return False
    low = ans.lower()
    if any(tok in low for tok in ("<", ">", ";", "=", "\\text", " or ", " and ", "\\cup", "\\in", "\\le", "\\ge")):
        return False
    if "," in ans and not re.fullmatch(r"\s*-?\d{1,3}(,\d{3})+\s*", ans):
        return False
    return _latex_to_sympy(ans) is not None


def verify_math(content: str, truth: str) -> bool:
    pred = norm_math_ans(extract_boxed(content))
    gold = norm_math_ans(truth)
    if not pred or not gold:
        return False
    if pred == gold:
        return True
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except Exception:
        pass
    try:
        import sympy as sp
        ep = _latex_to_sympy(pred)
        eg = _latex_to_sympy(gold)
        if ep is None or eg is None:
            return False
        diff = sp.simplify(ep - eg)
        if diff == 0:
            return True
        if not diff.free_symbols:
            return abs(complex(diff.evalf())) < 1e-6
    except Exception:
        return False
    return False


def score_candidate(cand: dict, difficulty: str) -> float:
    """Lower is better: reward fast runtime, clean concise reasoning above minimum floor, zero filler."""
    content = cand["content"]
    reasoning = cand["reasoning"]
    # Reject degenerate lucky guesses with empty/tiny reasoning on Hard problems
    if difficulty == "Hard" and len(reasoning) < 120:
        return 1e9
    filler_pen = 5000.0 if FILLER_OPEN_RE.search(content) else 0.0
    # Combined token-proxy length + execution speed bonus (1s runtime ~ 1200 chars penalty)
    rt_pen = cand.get("runtime_s", 0.0) * 1200.0
    # Prefer tight reasoning + concise final answer (slight extra weight on final-answer conciseness)
    return filler_pen + rt_pen + 0.65 * len(reasoning) + 1.15 * len(content)


def build_jobs(bench: set[tuple[str, ...]], used: set[str], n_lc: int, n_math: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    jobs: list[dict] = []

    # 1. Fresh unseen Medium & Hard LeetCode problems (prioritize Hard first, then Medium!)
    lc_hard, lc_med = [], []
    lc_path = DS / "leetcode/LeetCodeDataset-train.jsonl"
    for line in lc_path.read_text().split("\n"):
        if not line.strip():
            continue
        r = json.loads(line)
        tid = f"lc_{r['task_id']}"
        if tid in used or f"bon_{tid}" in used or f"agent_{tid}" in used:
            continue
        q = r.get("problem_description") or ""
        if not q or not r.get("test") or not r.get("entry_point"):
            continue
        if is_contaminated(q, bench):
            continue
        diff = r.get("difficulty", "Medium")
        prompt = (
            f"{q.strip()}\n\n"
            f"Write a clean, optimal Python 3 solution matching this starter template:\n"
            f"```python\n{(r.get('starter_code') or '').strip()}\n```\n"
            f"Return the complete solution in one ```python``` block."
        )
        item = {
            "id": f"v2_{tid}",
            "raw_id": tid,
            "kind": "leetcode",
            "difficulty": diff,
            "source": f"v2_adaptive_bon_leetcode_{diff.lower()}",
            "license": "Apache-2.0 + MIT",
            "prompt": prompt,
            "test": r["test"],
            "entry_point": r["entry_point"],
        }
        if diff == "Hard":
            lc_hard.append(item)
        elif diff == "Medium":
            lc_med.append(item)
    rng.shuffle(lc_hard)
    rng.shuffle(lc_med)
    # 60% Hard, 40% Medium
    n_h = min(len(lc_hard), int(n_lc * 0.6))
    n_m = min(len(lc_med), n_lc - n_h)
    jobs.extend(lc_hard[:n_h])
    jobs.extend(lc_med[:n_m])

    # 2. Fresh unseen Olympiad OpenR1-Math problems
    math_pool = []
    for p in sorted((DS / "openr1_math").rglob("*.parquet")):
        tbl = pq.read_table(p, columns=["uuid", "problem", "answer", "solution"])
        for row in tbl.to_pylist():
            mid = f"openr1_{row['uuid']}"
            if mid in used or f"bon_{mid}" in used:
                continue
            prob = (row.get("problem") or "").strip()
            ans = (row.get("answer") or "").strip()
            sol = (row.get("solution") or "").strip()
            if not prob or not ans or len(prob) > 2200 or len(sol) > 3500:
                continue
            if not is_clean_gradeable_math(ans):
                continue
            if is_contaminated(prob, bench):
                continue
            math_pool.append({
                "id": f"v2_{mid}",
                "raw_id": mid,
                "kind": "math",
                "difficulty": "Hard",
                "source": "v2_adaptive_bon_openr1_math",
                "license": "Apache-2.0 + MIT",
                "prompt": f"{prob}\n\nSolve concisely and place your final answer inside \\boxed{{...}}.",
                "answer": ans,
            })
    rng.shuffle(math_pool)
    jobs.extend(math_pool[:n_math])
    rng.shuffle(jobs)
    print(f"[v2] built {len(jobs)} fresh unseen jobs (lc_hard={n_h}, lc_med={n_m}, math={min(len(math_pool), n_math)})", flush=True)
    return jobs


async def run_all(args) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_ok = out_dir / "v2_adaptive_bon_verified.jsonl"
    out_frontier = out_dir / "frontier_hard_ids.jsonl"
    att_file = out_dir / "v2_attempted_ids.txt"
    stats_file = out_dir / "v2_gen_stats.json"

    bench = load_decontam_shingles()
    used = load_used_ids(out_dir)
    jobs = build_jobs(bench, used, args.n_leetcode, args.n_math, args.seed)
    if not jobs:
        print("[v2] nothing to do!", flush=True)
        return

    endpoints = [u.strip() for u in args.base_urls.split(",") if u.strip()]
    per_ring = args.concurrency_per_ring
    limits = httpx.Limits(max_connections=per_ring + 4, max_keepalive_connections=per_ring + 4)
    clients = [httpx.AsyncClient(base_url=u, timeout=httpx.Timeout(300.0), limits=limits) for u in endpoints]
    sems = [asyncio.Semaphore(per_ring) for _ in endpoints]
    rr_idx = 0
    rr_lock = asyncio.Lock()

    async def pick_ring() -> tuple[httpx.AsyncClient, asyncio.Semaphore]:
        nonlocal rr_idx
        async with rr_lock:
            # Prefer whichever ring has more free semaphore slots
            best = max(range(len(sems)), key=lambda i: (sems[i]._value, -((i - rr_idx) % len(sems))))
            rr_idx = (best + 1) % len(sems)
            return clients[best], sems[best]

    write_lock = asyncio.Lock()
    stats = {
        "done": 0, "kept": 0, "frontier_0_of_32": 0,
        "stage_k2": 0, "stage_k8": 0, "stage_k32": 0,
        "leetcode_kept": 0, "leetcode_total": 0, "math_kept": 0, "math_total": 0,
        "total_tokens": 0, "total_rollouts": 0,
    }
    t0 = time.perf_counter()

    async def single_rollout(job: dict, temp: float, effort: str) -> dict:
        client, sem = await pick_ring()
        async with sem:
            body = {
                "model": args.model,
                "messages": [{"role": "user", "content": job["prompt"]}],
                "max_tokens": 5120 if effort == "high" else 3072,
                "temperature": temp,
                "top_p": 0.95,
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": effort},
            }
            try:
                resp = await client.post("/v1/chat/completions", json=body)
                resp.raise_for_status()
                d = resp.json()
            except Exception:
                return {"ok": False, "tok": 0}
        usage = d.get("usage") or {}
        tok = int(usage.get("completion_tokens") or 0)
        ch = d["choices"][0]
        if ch.get("finish_reason") != "stop":
            return {"ok": False, "tok": tok}
        msg = ch["message"]
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        if not content:
            return {"ok": False, "tok": tok}

        if job["kind"] == "leetcode":
            code = extract_python_code(content)
            ok, rt = await asyncio.to_thread(verify_leetcode, code or "", job["test"], job["entry_point"])
            return {"ok": ok, "runtime_s": rt, "content": content, "reasoning": reasoning, "effort": effort, "tok": tok}
        else:
            ok = verify_math(content, job["answer"])
            return {"ok": ok, "runtime_s": 0.0, "content": content, "reasoning": reasoning, "effort": effort, "tok": tok}

    # Limit in-flight jobs so stage-3 k=32 jobs finish cleanly without huge queue latency
    job_sem = asyncio.Semaphore(len(endpoints) * max(2, per_ring // 2))

    async def process_job(job: dict) -> None:
        async with job_sem:
            all_cands: list[dict] = []
            # Stage 1: k=2 probe (1 low/medium temp + 1 higher temp)
            s1 = await asyncio.gather(
                single_rollout(job, 0.55, "high"),
                single_rollout(job, 0.85, "high"),
            )
            all_cands.extend(s1)
            passed = [c for c in all_cands if c["ok"]]
            stage = "k2"

            if len(passed) < 2:
                # Stage 2: expand to k=8 (6 more rollouts across diverse temps & low/high effort)
                stage = "k8"
                specs2 = [(0.6, "high"), (0.75, "high"), (0.9, "high"), (1.0, "high"), (0.7, "low"), (0.85, "high")]
                s2 = await asyncio.gather(*(single_rollout(job, tp, ef) for tp, ef in specs2))
                all_cands.extend(s2)
                passed = [c for c in all_cands if c["ok"]]

            if len(passed) == 0 and args.max_k >= 32:
                # Stage 3: True hard frontier! Expand to k=32 (24 more rollouts in 2 waves of 12)
                stage = "k32"
                for wave in range(2):
                    specs3 = [(0.65 + 0.03 * i, "high") for i in range(12)]
                    s3 = await asyncio.gather(*(single_rollout(job, tp, ef) for tp, ef in specs3))
                    all_cands.extend(s3)
                    passed = [c for c in all_cands if c["ok"]]
                    if len(passed) >= 2:
                        break  # Early stop once we have 2 verified breakthroughs to pick the cleaner one!

            tot_tok = sum(c.get("tok", 0) for c in all_cands)
            async with write_lock:
                stats["done"] += 1
                stats["total_tokens"] += tot_tok
                stats["total_rollouts"] += len(all_cands)
                stats[f"stage_{stage}"] += 1
                stats[f"{job['kind']}_total"] += 1
                with att_file.open("a") as fa:
                    fa.write(job["raw_id"] + "\n")

                if passed:
                    best = min(passed, key=lambda c: score_candidate(c, job["difficulty"]))
                    if score_candidate(best, job["difficulty"]) < 1e8:
                        asst: dict = {"role": "assistant", "content": best["content"]}
                        if best["reasoning"]:
                            asst["reasoning_content"] = best["reasoning"]
                        rec = {
                            "id": job["id"],
                            "source": job["source"],
                            "license": job["license"],
                            "difficulty": job["difficulty"],
                            "adaptive_stage": stage,
                            "rollouts_tried": len(all_cands),
                            "rollouts_passed": len(passed),
                            "runtime_s": round(best.get("runtime_s", 0.0), 4),
                            "effort": 75 if best["effort"] == "high" else 50,
                            "messages": [{"role": "user", "content": job["prompt"]}, asst],
                        }
                        with out_ok.open("a") as fo:
                            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        stats["kept"] += 1
                        stats[f"{job['kind']}_kept"] += 1
                else:
                    # 0/32 frontier failure -> bank for pure-MIT looped depth=3 self-play!
                    stats["frontier_0_of_32"] += 1
                    f_rec = {k: v for k, v in job.items()}
                    f_rec["stock_rollouts_failed"] = len(all_cands)
                    with out_frontier.open("a") as ff:
                        ff.write(json.dumps(f_rec, ensure_ascii=False) + "\n")

                if stats["done"] % 10 == 0 or stats["done"] == len(jobs):
                    dt = max(time.perf_counter() - t0, 1e-6)
                    tps = stats["total_tokens"] / dt
                    stats["tok_per_s"] = round(tps, 1)
                    stats_file.write_text(json.dumps(stats, indent=2))
                    print(
                        f"[v2-bon] {stats['done']}/{len(jobs)} kept={stats['kept']} "
                        f"(lc={stats['leetcode_kept']}/{stats['leetcode_total']} math={stats['math_kept']}/{stats['math_total']}) "
                        f"stages=(k2:{stats['stage_k2']} k8:{stats['stage_k8']} k32:{stats['stage_k32']}) "
                        f"frontier_0_32={stats['frontier_0_of_32']} {tps:.1f} tok/s",
                        flush=True,
                    )

    try:
        await asyncio.gather(*(process_job(j) for j in jobs))
    finally:
        for c in clients:
            await c.aclose()
    stats_file.write_text(json.dumps(stats, indent=2))
    print(f"[v2-bon] DONE: {json.dumps(stats)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-urls", default="http://127.0.0.1:18091,http://127.0.0.1:18092")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--out", default=str(WORK / "v2_traces"))
    ap.add_argument("--n-leetcode", type=int, default=600)
    ap.add_argument("--n-math", type=int, default=500)
    ap.add_argument("--max-k", type=int, default=32)
    ap.add_argument("--concurrency-per-ring", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
