#!/usr/bin/env python3
"""v3 Platinum Order-Statistics Trace Factory (Pure Stock T=1 via StarGate Dual-Ring).

Distribution-free bottom-5th-percentile length selection on hard, verified, 13-gram decontaminated tasks:
  1. Pure Stock T=1 generator across BOTH DGX Spark rings via StarGate (http://127.0.0.1:30000/v1) —
     zero `v2` anti-stop contamination, 100% native Stock distribution, prompt-prefix caching across
     rollouts of the same problem, ~600+ tok/s aggregate!
  2. Hard-only verified pool (100% MIT/Apache-2.0, 13-gram decontaminated against 1,666 benchmark items):
       - LeetCode Hard (full Python test harness)
       - Hard Olympiad OpenR1-Math (SymPy exact verifier)
       - MIT Procedural Finance + GameDev + Long-Ctx Repo Audits
  3. Order-Statistics Bottom-5% Algorithm (100% authentic true effort tags — zero relabeling):
       - 80% Ascending Escalation (`e = 15 -> 25 -> 50 -> 75`):
           * Probe each rung with `probe_k = 4` rollouts to find the lowest viable effort rung.
           * Easy-slop filter: if `e = 15` passes 4/4 with median < 250 tok -> skip as trivial!
           * Once a viable rung is found, sample batches of valid passing rollouts AT THAT RUNG
             until `m_valid >= m_target` (default `m = 25`, E[quantile] = 3.8%, P(bottom 5%) = 72.3%)
             or total rollouts at that rung hit `max_rollouts` (default `40`).
       - 20% Dedicated Native `e = 75` (`high`):
           * Same order-statistics loop (`m_target = 25`, `max_rollouts = 40`, hard cap `<= 10,000` tok)
             run directly at `Reasoning Effort: 75` so `high` gets its own certified bottom-5% gems!
       - Hard length ceiling: reject any rollout > `max_keep_tokens` (default `10,000`).
       - Keeps strictly the shortest verified passing trace L_(1) (with execution speed tie-breaker
         within 10% length on LeetCode Hard!) and logs full empirical distribution stats
         (`median_tok`, `iqr_tok`, `p10_tok`, `min_tok`, `compression_ratio`, `est_quantile`).
  4. Stops cleanly once `target_kept` (default `500`) certified bottom-5% hard problems are collected,
     plus generates `150` Stock Thinking retention rows (`e=50/75`) upfront so retention anchors both
     Direct chat and `<think>`/`</think>` calibration.

License: MIT.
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
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import pyarrow.parquet as pq

WORK = Path(str(_WS_ROOT / "dsv41-loop-train"))
DS = WORK / "datasets"
V3_DIR = WORK / "v3_generators"
sys.path.insert(0, str(V3_DIR))

from gen_finance_trading import verify_finance_task
from gen_gamedev import verify_gamedev_task
from c11_verifier import verify_c11_task
from multilang_verifier import verify_multilang_task


# ---- 13-gram benchmark decontamination ----------------------------------------------------------
def shingles_13(text: str) -> set[tuple[str, ...]]:
    w = re.findall(r"[a-z0-9]+", (text or "").lower())
    if len(w) < 13:
        return set()
    return {tuple(w[i : i + 13]) for i in range(len(w) - 12)}


def load_benchmark_shingles() -> set[tuple[str, ...]]:
    s: set[tuple[str, ...]] = set()
    n_items = 0
    for p in sorted((DS / "decontam/lcb").glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            r = json.loads(line)
            s |= shingles_13(r.get("question_content", "") + " " + r.get("question_title", ""))
            n_items += 1
    lcb6_eval = Path(str(_WS_ROOT / "dsv41-loop-eval/bench_data/problems_lcb60_plus.jsonl"))
    if lcb6_eval.is_file():
        for line in lcb6_eval.read_text(encoding="utf-8").split("\n"):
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
    print(f"[v3-decontam] indexed {n_items} benchmark items ({len(s)} 13-grams)", flush=True)
    return s


def is_contaminated(text: str, bench: set[tuple[str, ...]]) -> bool:
    return bool(shingles_13(text) & bench)


# ---- Hygiene & deterministic verifiers ----------------------------------------------------------
def has_repetition_loop(text: str) -> bool:
    if not text or len(text) < 400:
        return False
    seen: Counter[str] = Counter()
    step = 48
    for i in range(0, len(text) - step, step):
        chunk = text[i : i + step].strip()
        if len(chunk) >= 24:
            seen[chunk] += 1
            if seen[chunk] >= 5:
                return True
    return False


CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def is_hygiene_ok(content: str, reasoning: str) -> tuple[bool, str]:
    if not (content or "").strip():
        return False, "empty_content"
    if (content or "").count("```") % 2 == 1:
        return False, "unclosed_fence"
    if len((reasoning or "").strip()) < 100:
        return False, "too_short_reasoning"
    if CJK_RE.search(content or "") or CJK_RE.search(reasoning or ""):
        return False, "cjk_bleed"
    if has_repetition_loop(content) or has_repetition_loop(reasoning):
        return False, "repetition_loop"
    return True, "ok"


def extract_python_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py|python3)?\s*\n(.*?)```", text or "", flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    if "class Solution" in (text or "") or "def " in (text or ""):
        return (text or "").strip()
    return None


def verify_leetcode(code: str, test_code: str, entry_point: str, timeout_s: float = 8.0) -> tuple[bool, str, float]:
    if not code or not test_code:
        return False, "no_code", 999.0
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
        return (res.returncode == 0), ("lc_pass" if res.returncode == 0 else "lc_fail"), dt
    except subprocess.TimeoutExpired:
        return False, "lc_tle", 999.0
    except Exception:
        return False, "lc_err", 999.0
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def extract_boxed(text: str) -> str | None:
    idx = (text or "").rfind("\\boxed{")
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
    for pat in (r"\\left", r"\\right", r"\\,", r"\\!", r"\\;", r"\\ ", r"\$", r"\\(?:text|textbf|mathrm|mathbf)\{([^}]*)\}"):
        s = re.sub(pat, r"\1" if "text" in pat else "", s)
    s = re.sub(r"^\s*\([A-Ea-e]\)\s*", "", s)
    if "=" in s:
        s = s.rsplit("=", 1)[-1].strip()
    s = s.replace("{,}", "")
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\^{\s*\\circ\s*}|\\circ", "", s)
    s = re.sub(r"\s+", "", s).rstrip(".")
    return s


def _latex_to_sympy(s: str):
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    t = norm_math_ans(s)
    if not t or len(t) > 96:
        return None
    t = re.sub(r"(^|[+\-(])(\d+)\\frac", r"\1(\2+\\frac", t)
    for _ in range(8):
        nt = re.sub(
            r"\\frac\s*(?:\{([^{}]+)\}|([0-9a-zA-Z]))\s*(?:\{([^{}]+)\}|([0-9a-zA-Z]))",
            lambda m: f"(({m.group(1) or m.group(2)})/({m.group(3) or m.group(4)}))",
            t,
        )
        nt = re.sub(r"\\sqrt\[(\d+)\]\{([^{}]+)\}", r"((\2)**(1/(\1)))", nt)
        nt = re.sub(r"\\sqrt\s*(?:\{([^{}]+)\}|([0-9a-zA-Z]))", lambda m: f"sqrt({m.group(1) or m.group(2)})", nt)
        if nt == t:
            break
        t = nt
    if t.count("(") > t.count(")"):
        t += ")" * (t.count("(") - t.count(")"))
    t = t.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*")
    t = t.replace("{", "(").replace("}", ")").replace("^", "**")
    if "\\" in t:
        return None
    try:
        trans = standard_transformations + (implicit_multiplication_application,)
        return parse_expr(
            t,
            local_dict={"pi": sp.pi, "e": sp.E, "sqrt": sp.sqrt, "log": sp.log, "ln": sp.log},
            transformations=trans,
        )
    except Exception:
        return None


def is_clean_gradeable_math(ans: str) -> bool:
    if not ans or len(ans) > 64:
        return False
    low = ans.lower()
    if any(tok in low for tok in ("<", ">", ";", "=", "\\text", " or ", " and ", "\\cup", "\\in", "\\le", "\\ge")):
        return False
    if "," in ans and not re.fullmatch(r"\s*-?\d{1,3}(,\d{3})+\s*", ans):
        return False
    return _latex_to_sympy(ans) is not None


def verify_math(content: str, truth: str) -> tuple[bool, str, float]:
    pred = norm_math_ans(extract_boxed(content))
    gold = norm_math_ans(truth)
    if not pred or not gold:
        return False, "no_boxed", 0.0
    if pred == gold:
        return True, "exact", 0.0
    try:
        if abs(float(pred) - float(gold)) < 1e-6:
            return True, "float", 0.0
    except Exception:
        pass
    try:
        import sympy as sp

        ep = _latex_to_sympy(pred)
        eg = _latex_to_sympy(gold)
        if ep is None or eg is None:
            return False, "parse_fail", 0.0
        diff = sp.simplify(ep - eg)
        if diff == 0:
            return True, "sympy", 0.0
        if not diff.free_symbols and abs(complex(diff.evalf())) < 1e-6:
            return True, "sympy_num", 0.0
    except Exception:
        return False, "sympy_err", 0.0
    return False, "wrong", 0.0


def verify_job(job: dict[str, Any], content: str) -> tuple[bool, str, float]:
    kind = job["kind"]
    if kind == "leetcode":
        code = extract_python_code(content)
        return verify_leetcode(code or "", job["test"], job["entry_point"])
    if kind == "math":
        return verify_math(content, job["answer"])
    if kind == "finance_trading":
        t0 = time.perf_counter()
        ok, msg = verify_finance_task(job["raw_task"], content)
        return ok, msg, time.perf_counter() - t0
    if kind == "gamedev":
        t0 = time.perf_counter()
        ok, msg = verify_gamedev_task(job["raw_task"], content)
        return ok, msg, time.perf_counter() - t0
    if kind == "c11":
        return verify_c11_task(job["raw_task"], content)
    if kind in ("cpp20", "rust", "ts"):
        return verify_multilang_task(job["raw_task"], content)
    return False, "unknown_kind", 999.0


# ---- Hard-Only Prompt Pool Builder --------------------------------------------------------------
def build_hard_pool(
    bench: set[tuple[str, ...]],
    n_lc_hard: int,
    n_math_hard: int,
    n_mit_proc: int,
    native_high_frac: float,
    seed: int,
    max_per_template: int = 30,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    jobs: list[dict[str, Any]] = []

    lc_hard: list[dict[str, Any]] = []
    lc_path = DS / "leetcode/LeetCodeDataset-train.jsonl"
    for line in lc_path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("difficulty") != "Hard":
            continue
        q = (r.get("problem_description") or "").strip()
        if not q or not r.get("test") or not r.get("entry_point"):
            continue
        if is_contaminated(q, bench):
            continue
        prompt = (
            f"{q}\n\n"
            f"Write a clean, optimal Python 3 solution matching this starter template:\n"
            f"```python\n{(r.get('starter_code') or '').strip()}\n```\n"
            f"Return only the complete solution in one ```python``` code block."
        )
        lc_hard.append({
            "id": f"v3_lc_hard_{r['task_id']}",
            "kind": "leetcode",
            "source": "v3_leetcode_hard",
            "license": "MIT",
            "prompt": prompt,
            "test": r["test"],
            "entry_point": r["entry_point"],
        })
    rng.shuffle(lc_hard)
    chosen_lc = lc_hard[:n_lc_hard]
    jobs.extend(chosen_lc)

    math_pool: list[dict[str, Any]] = []
    for p in sorted((DS / "openr1_math").rglob("*.parquet")):
        tbl = pq.read_table(p, columns=["uuid", "problem", "answer", "solution"])
        for row in tbl.to_pylist():
            prob = (row.get("problem") or "").strip()
            ans = (row.get("answer") or "").strip()
            sol = (row.get("solution") or "").strip()
            if not prob or not ans or len(prob) > 2200 or len(sol) < 800 or len(sol) > 4500:
                continue
            if not is_clean_gradeable_math(ans):
                continue
            if is_contaminated(prob, bench):
                continue
            math_pool.append({
                "id": f"v3_math_{row['uuid']}",
                "kind": "math",
                "source": "v3_openr1_math_hard",
                "license": "Apache-2.0",
                "prompt": f"{prob}\n\nSolve cleanly and place your final answer inside \\boxed{{...}}.",
                "answer": ans,
            })
    rng.shuffle(math_pool)
    chosen_math = math_pool[:n_math_hard]
    jobs.extend(chosen_math)

    proc_pool: list[dict[str, Any]] = []
    proc_p = V3_DIR / "out/v3_all_code_prompts.jsonl"
    if proc_p.is_file():
        for line in proc_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            t = json.loads(line)
            if is_contaminated(t["prompt"], bench):
                continue
            proc_pool.append({
                "id": f"v3_proc_{t['id']}",
                "kind": t["domain"],
                "source": f"v3_{t['domain']}_{t['family']}",
                "license": "MIT",
                "prompt": t["prompt"],
                "raw_task": t,
            })
    rng.shuffle(proc_pool)
    if max_per_template > 0:
        tpl_seen: dict[str, int] = {}
        filtered_proc: list[dict[str, Any]] = []
        for item in proc_pool:
            tpl = "_".join(item["raw_task"]["id"].split("_")[:-1])
            if tpl_seen.get(tpl, 0) < max_per_template:
                tpl_seen[tpl] = tpl_seen.get(tpl, 0) + 1
                filtered_proc.append(item)
        proc_pool = filtered_proc
    chosen_proc = proc_pool[:n_mit_proc]
    jobs.extend(chosen_proc)

    c11_pool: list[dict[str, Any]] = []
    c11_p = V3_DIR / "out/v3_c11_prompts.jsonl"
    if c11_p.is_file():
        for line in c11_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            t = json.loads(line)
            if is_contaminated(t["prompt"], bench):
                continue
            c11_pool.append({
                "id": f"v3_{t['id']}",
                "kind": "c11",
                "source": t["source"],
                "license": "MIT",
                "prompt": t["prompt"],
                "raw_task": t,
                "track": "native_high",
            })

    ml_pool: list[dict[str, Any]] = []
    ml_p = V3_DIR / "out/v3_multilang_prompts.jsonl"
    if ml_p.is_file():
        for line in ml_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            t = json.loads(line)
            if is_contaminated(t["prompt"], bench):
                continue
            ml_pool.append({
                "id": f"v3_{t['id']}",
                "kind": t["kind"],
                "source": t["source"],
                "license": "MIT",
                "prompt": t["prompt"],
                "raw_task": t,
                "track": "native_high",
            })

    if native_high_frac >= 0.999:
        for j in jobs:
            j["track"] = "native_high"
    else:
        hard_indices = [i for i, j in enumerate(jobs) if j["kind"] in ("leetcode", "math")]
        rng.shuffle(hard_indices)
        n_native_high = int(len(jobs) * native_high_frac)
        native_high_set = set(hard_indices[:n_native_high])
        for i, j in enumerate(jobs):
            j["track"] = "native_high" if i in native_high_set else "escalate"

    rng.shuffle(jobs)
    # Prioritize curated ASan/UBSan C11 + C++20/Rust/TypeScript systems tasks right at the front!
    jobs = c11_pool + ml_pool + jobs
    print(
        f"[v3-pool] Built {len(jobs)} decontaminated hard jobs: "
        f"c11={len(c11_pool)} multilang={len(ml_pool)} lc_hard={len(chosen_lc)} math_hard={len(chosen_math)} mit_proc={len(chosen_proc)} | "
        f"escalate={sum(j['track']=='escalate' for j in jobs)} "
        f"native_high={sum(j['track']=='native_high' for j in jobs)}",
        flush=True,
    )
    return jobs


# ---- Live Stock T=1 Sampler (via StarGate) ------------------------------------------------------
async def sample_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    model: str,
    prompt: str,
    effort: int,
    max_tokens: int,
    temp: float,
) -> tuple[str, str, int, str] | None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp,
        "top_p": 0.95,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {
            "enable_thinking": True,
            "reasoning_effort": effort,
        },
    }
    async with sem:
        for attempt in range(3):
            try:
                resp = await client.post(f"{url.rstrip('/')}/chat/completions", json=payload)
                resp.raise_for_status()
                data = resp.json()
                choice = data["choices"][0]
                msg = choice["message"]
                content = str(msg.get("content") or "")
                reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
                out_toks = int((data.get("usage") or {}).get("completion_tokens") or 0)
                fr = str(choice.get("finish_reason") or "")
                return content, reasoning, out_toks, fr
            except httpx.ReadTimeout:
                print(f"[v3-warn] ReadTimeout (e={effort}, cap={max_tokens}) -> dropping without retry to prevent zombies", flush=True)
                return None
            except Exception as exc:
                print(f"[v3-warn] sample_one err (attempt {attempt+1}/3, e={effort}): {type(exc).__name__}: {exc}", flush=True)
                await asyncio.sleep(2.0 * (attempt + 1))
    return None


def _quantile(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


async def solve_order_stats(
    job: dict[str, Any],
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    model: str,
    m_target: int,
    max_rollouts: int,
    max_keep_tokens: int,
    on_progress=None,
) -> tuple[str, dict[str, Any] | None]:
    """Distribution-free bottom-5% order-statistics sampler for a single hard problem."""
    if job["track"] == "native_high":
        rungs = [(75, min(10240, max_keep_tokens + 240))]
    else:
        rungs = [
            (15, min(3072, max_keep_tokens)),
            (25, min(5120, max_keep_tokens)),
            (50, min(8192, max_keep_tokens)),
            (75, min(10240, max_keep_tokens + 240)),
        ]

    probe_k = 4
    batch_k = 8
    sample_temp = 1.0  # Strictly i.i.d. draws at DeepSeek-V4.1's native temp=1.0 for exact Beta(1, m) Wilks bounds!
    probe_log: list[str] = []

    win_eff: int | None = None
    win_cap: int = max_keep_tokens
    win_rung_idx: int = 0
    passing: list[tuple[int, float, str, str, str]] = []  # (out_toks, rt_s, content, reasoning, vmsg)
    longest_fail: tuple[int, str, str, str] | None = None  # (out_toks, content, reasoning, why) for DPO sidecar
    rollouts_at_win = 0

    # Phase A: Probe ascending rungs (4 shots/rung) to find the lowest viable effort rung
    for r_idx, (eff, cap_tok) in enumerate(rungs):
        if on_progress:
            on_progress(job["id"], {"kind": job["kind"], "track": job["track"], "phase": f"probe e={eff}", "effort": eff, "m": 0, "m_target": m_target, "rollouts": 0, "valid_toks": []})
        probe_tasks = [
            asyncio.create_task(sample_one(client, sem, url, model, job["prompt"], eff, cap_tok, sample_temp))
            for _ in range(probe_k)
        ]
        rung_pass: list[tuple[int, float, str, str, str]] = []
        probe_done = 0
        for fut in asyncio.as_completed(probe_tasks):
            r = await fut
            probe_done += 1
            if r is not None:
                content, reasoning, out_toks, fr = r
                if fr != "length" and 0 < out_toks <= max_keep_tokens:
                    hyg_ok, _ = is_hygiene_ok(content, reasoning)
                    if hyg_ok:
                        ok, vmsg, rt_s = await asyncio.to_thread(verify_job, job, content)
                        if ok:
                            rung_pass.append((out_toks, rt_s, content, reasoning, vmsg))
                        elif longest_fail is None or out_toks > longest_fail[0]:
                            longest_fail = (out_toks, content, reasoning, vmsg)
                elif fr == "length" and reasoning and len(reasoning) > 64 and not CJK_RE.search(reasoning):
                    if longest_fail is None or out_toks > longest_fail[0]:
                        longest_fail = (out_toks, content, reasoning, "length_cap")
            if on_progress:
                on_progress(job["id"], {"kind": job["kind"], "track": job["track"], "phase": f"probe e={eff}", "effort": eff, "m": len(rung_pass), "m_target": m_target, "rollouts": probe_done, "valid_toks": sorted(x[0] for x in rung_pass)})

        probe_log.append(f"e{eff}:{len(rung_pass)}/{probe_k}")

        # Auto easy-slop rejection: e=15 passes 4/4 in median < 250 tokens -> too trivial!
        if eff == 15 and len(rung_pass) == probe_k:
            med_p = statistics.median([x[0] for x in rung_pass])
            if med_p < 250:
                return "easy_slop", {"id": job["id"], "kind": job["kind"], "e15_med_tok": int(med_p)}

        # Viable rung criterion: >=2/4 for math at low effort (blocks lucky guesses), >=1/4 otherwise
        min_viable = 2 if (job["kind"] == "math" and eff <= 25) else 1
        if len(rung_pass) >= min_viable:
            win_eff = eff
            win_cap = cap_tok
            win_rung_idx = r_idx
            passing = rung_pass
            rollouts_at_win = probe_k
            break

    if win_eff is None:
        return "fail", {"id": job["id"], "kind": job["kind"], "track": job["track"], "probes": ",".join(probe_log)}

    # Phase B: Order-statistics sampling AT THE WINNING RUNG until m_valid >= m_target or max_rollouts.
    # Smart mid-flight escalation: if a lower rung (e < 75) was a lucky 1/4 probe and starves (<20% pass
    # rate after >=16 rollouts), step up one effort rung so we collect a true m=25 bottom-5% distribution!
    best_fallback: tuple[int, list[tuple[int, float, str, str, str]], int] | None = None
    while len(passing) < m_target and rollouts_at_win < max_rollouts:
        if (
            win_rung_idx + 1 < len(rungs)
            and rollouts_at_win >= 16
            and (len(passing) / max(1, rollouts_at_win)) < 0.20
        ):
            if best_fallback is None or len(passing) > len(best_fallback[1]):
                best_fallback = (win_eff, list(passing), rollouts_at_win)
            probe_log.append(f"starved_e{win_eff}:{len(passing)}/{rollouts_at_win}->stepup")
            win_rung_idx += 1
            win_eff, win_cap = rungs[win_rung_idx]
            passing = []
            rollouts_at_win = 0
            continue

        # Dead-wood & heavy-task graduation guards on top rung:
        # 1) Dead-wood: drop broken/impossible (<6%) items cleanly.
        # 2) Heavy-task graduation: if a near-10k task already has m >= 10 certified passes after >= 40 rollouts
        #    at < 35% pass rate, graduate cleanly instead of burning 80-120 rollouts on the tail.
        if win_rung_idx + 1 >= len(rungs):
            if rollouts_at_win >= 50 and len(passing) < 3:
                probe_log.append(f"earlystop_e{win_eff}:{len(passing)}/{rollouts_at_win}")
                break
            if rollouts_at_win >= 100 and len(passing) < 8:
                probe_log.append(f"earlystop_e{win_eff}:{len(passing)}/{rollouts_at_win}")
                break
            if rollouts_at_win >= 40 and len(passing) >= 10 and (len(passing) / rollouts_at_win) < 0.35:
                probe_log.append(f"graduate_e{win_eff}:{len(passing)}/{rollouts_at_win}")
                break

        if on_progress:
            on_progress(job["id"], {"kind": job["kind"], "track": job["track"], "phase": f"sampling e={win_eff}", "effort": win_eff, "m": len(passing), "m_target": m_target, "rollouts": rollouts_at_win, "valid_toks": sorted(x[0] for x in passing)})
        rem_rollouts = max_rollouts - rollouts_at_win
        # Dynamic right-tail runaway cap once m >= 4: cuts verbose >1.6x-median outliers without biasing L_(1)
        dyn_cap = win_cap
        if len(passing) >= 4:
            cur_med = int(statistics.median(x[0] for x in passing))
            dyn_cap = min(win_cap, max(2500, int(cur_med * 1.6)))
        # Dynamic batch size: estimate pass rate so we don't massively overshoot m_target
        est_p = max(0.15, len(passing) / max(1, rollouts_at_win))
        need_passes = m_target - len(passing)
        want_k = min(rem_rollouts, max(2, min(batch_k, int(round(need_passes / est_p)) + 1)))
        tasks = [
            asyncio.create_task(sample_one(client, sem, url, model, job["prompt"], win_eff, dyn_cap, sample_temp))
            for _ in range(want_k)
        ]
        try:
            for fut in asyncio.as_completed(tasks):
                r = await fut
                rollouts_at_win += 1
                if r is not None:
                    content, reasoning, out_toks, fr = r
                    if fr != "length" and 0 < out_toks <= max_keep_tokens:
                        hyg_ok, _ = is_hygiene_ok(content, reasoning)
                        if hyg_ok:
                            ok, vmsg, rt_s = await asyncio.to_thread(verify_job, job, content)
                            if ok:
                                passing.append((out_toks, rt_s, content, reasoning, vmsg))
                            elif longest_fail is None or out_toks > longest_fail[0]:
                                longest_fail = (out_toks, content, reasoning, vmsg)
                    elif fr == "length" and reasoning and len(reasoning) > 64 and not CJK_RE.search(reasoning):
                        if longest_fail is None or out_toks > longest_fail[0]:
                            longest_fail = (out_toks, content, reasoning, "length_cap")
                if on_progress:
                    on_progress(job["id"], {"kind": job["kind"], "track": job["track"], "phase": f"sampling e={win_eff}", "effort": win_eff, "m": len(passing), "m_target": m_target, "rollouts": rollouts_at_win, "valid_toks": sorted(x[0] for x in passing)})
                # Cancel remaining stragglers immediately once target m (or heavy graduation) is reached!
                if len(passing) >= m_target or (
                    win_rung_idx + 1 >= len(rungs)
                    and rollouts_at_win >= 40
                    and len(passing) >= 10
                    and (len(passing) / rollouts_at_win) < 0.35
                ):
                    break
        finally:
            pending = [t for t in tasks if not t.done()]
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

    # Never lose a working trace if a stepped-up rung produced fewer passes
    if best_fallback is not None and len(passing) < len(best_fallback[1]):
        win_eff, passing, rollouts_at_win = best_fallback
    if not passing:
        return "fail", {"id": job["id"], "kind": job["kind"], "track": job["track"], "probes": ",".join(probe_log)}

    # Pick certified bottom-5% shortest passing trace (with runtime tie-breaker within 10% length on code!)
    passing.sort(key=lambda x: x[0])
    min_tok = passing[0][0]
    if job["kind"] in ("leetcode", "finance_trading", "gamedev"):
        near_min = [x for x in passing if x[0] <= min_tok * 1.10]
        near_min.sort(key=lambda x: (x[1], x[0]))
        best = near_min[0]
    else:
        best = passing[0]

    toks_sorted = sorted(x[0] for x in passing)
    med_tok = int(statistics.median(toks_sorted))
    q25 = _quantile(toks_sorted, 0.25)
    q75 = _quantile(toks_sorted, 0.75)
    p10 = _quantile(toks_sorted, 0.10)
    m_valid = len(passing)
    out_toks, rt_s, best_content, best_reasoning, vmsg = best

    row = {
        "id": job["id"],
        "source": job["source"],
        "kind": "sup",
        "mode": "think",
        "effort": win_eff,
        "license": job["license"],
        "messages": [
            {"role": "user", "content": job["prompt"]},
            {"role": "assistant", "content": best_content, "reasoning_content": best_reasoning},
        ],
        "meta": {
            "track": job["track"],
            "probes": ",".join(probe_log),
            "winning_effort": win_eff,
            "m_valid": m_valid,
            "rollouts_at_win": rollouts_at_win,
            "win_pass_rate": round(m_valid / max(1, rollouts_at_win), 3),
            "completion_tokens": out_toks,
            "min_tok": min_tok,
            "p10_tok": p10,
            "median_tok": med_tok,
            "iqr_tok": q75 - q25,
            "valid_toks": toks_sorted,
            "compression_ratio": round(out_toks / max(1, med_tok), 3),
            "est_quantile": round(1.0 / (m_valid + 1), 4),
            "p_in_bottom_5pct": round(1.0 - (0.95 ** m_valid), 3),
            "runtime_s": round(rt_s, 3),
            "reasoning_chars": len(best_reasoning),
            "content_chars": len(best_content),
            "verify": vmsg,
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    }
    # Zero-cost on-policy DPO sidecar: captures BOTH verbose-but-correct L_(m) AND longest failing trace
    worst_pass = passing[-1] if (len(passing) >= 2 and passing[-1][0] > out_toks) else None
    dpo_pair: dict[str, Any] = {
        "id": job["id"],
        "source": job["source"],
        "effort": win_eff,
        "license": job["license"],
        "prompt": job["prompt"],
        "chosen": {
            "content": best_content,
            "reasoning_content": best_reasoning,
            "completion_tokens": out_toks,
            "verify": vmsg,
        },
        "rejected_long_pass": (
            {
                "content": worst_pass[2],
                "reasoning_content": worst_pass[3],
                "completion_tokens": worst_pass[0],
                "verify": worst_pass[4],
            }
            if worst_pass is not None
            else None
        ),
        "rejected_fail": (
            {
                "content": longest_fail[1],
                "reasoning_content": longest_fail[2],
                "completion_tokens": longest_fail[0],
                "verify": longest_fail[3],
            }
            if longest_fail is not None
            else None
        ),
        "meta": {
            "m_valid": m_valid,
            "rollouts_at_win": rollouts_at_win,
            "median_tok": med_tok,
            "finished_at": row["meta"]["finished_at"],
        },
    }
    row["_dpo_pair"] = dpo_pair
    return "keep", row


async def generate_thinking_retention(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    model: str,
    n_ret: int,
    out_path: Path,
    bench: set[tuple[str, ...]],
    seed: int,
) -> None:
    if n_ret <= 0:
        return
    done_ids: set[str] = set()
    if out_path.is_file():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["id"])
    if len(done_ids) >= n_ret:
        print(f"[v3-ret] Already have {len(done_ids)} Stock Thinking retention rows -> skipping.", flush=True)
        return

    rng = random.Random(seed + 77)
    prompts: list[tuple[str, str]] = []
    for p in sorted((DS / "ultrachat").rglob("*.parquet")):
        tbl = pq.read_table(p, columns=["prompt", "prompt_id"])
        for row in tbl.to_pylist():
            pr = (row.get("prompt") or "").strip()
            pid = f"v3_ret_think_{row.get('prompt_id', len(prompts))}"
            if 40 <= len(pr) <= 1200 and pid not in done_ids and not is_contaminated(pr, bench):
                prompts.append((pid, pr))
            if len(prompts) >= n_ret * 4:
                break
        if len(prompts) >= n_ret * 4:
            break
    rng.shuffle(prompts)
    todo = prompts[: (n_ret - len(done_ids)) + 40]
    print(f"[v3-ret] Generating {n_ret - len(done_ids)} Stock Thinking retention rows (e=50/75)...", flush=True)

    lock = asyncio.Lock()
    kept = len(done_ids)

    async def one(pid: str, pr: str, eff: int) -> None:
        nonlocal kept
        if kept >= n_ret:
            return
        r = await sample_one(client, sem, url, model, pr, eff, 4096, 0.7)
        if r is None:
            return
        content, reasoning, out_toks, fr = r
        if fr == "length" or out_toks <= 0 or out_toks > 3500:
            return
        hyg_ok, _ = is_hygiene_ok(content, reasoning)
        if not hyg_ok:
            return
        rec = {
            "id": pid,
            "source": "v3_stock_thinking_ret",
            "kind": "ret",
            "mode": "think",
            "effort": eff,
            "license": "MIT",
            "messages": [
                {"role": "user", "content": pr},
                {"role": "assistant", "content": content, "reasoning_content": reasoning},
            ],
            "meta": {"completion_tokens": out_toks, "effort": eff},
        }
        async with lock:
            if kept >= n_ret:
                return
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1

    coros = [one(pid, pr, 50 if i % 2 == 0 else 75) for i, (pid, pr) in enumerate(todo)]
    await asyncio.gather(*coros)
    print(f"[v3-ret] Done: {kept} Stock Thinking retention rows -> {out_path}", flush=True)


async def run_all(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "v3_concise_traces.jsonl"
    dpo_path = out_dir / "v3_dpo_pairs.jsonl"
    fail_path = out_dir / "v3_concise_fails.jsonl"
    slop_path = out_dir / "v3_easy_slop_skipped.jsonl"
    ret_path = out_dir / "v3_stock_thinking_ret.jsonl"

    bench = load_benchmark_shingles()
    jobs = build_hard_pool(
        bench=bench,
        n_lc_hard=args.n_lc_hard,
        n_math_hard=args.n_math_hard,
        n_mit_proc=args.n_mit_proc,
        native_high_frac=args.native_high_frac,
        seed=args.seed,
        max_per_template=args.max_per_template,
    )

    done_ids: set[str] = set()
    kept_existing = 0
    for p in (out_path, fail_path, slop_path):
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    done_ids.add(json.loads(ln)["id"])
                    if p == out_path:
                        kept_existing += 1

    todo = [j for j in jobs if j["id"] not in done_ids]
    print(
        f"[v3-factory] url={args.url} conc={args.concurrency} m_target={args.m_target} "
        f"max_rollouts={args.max_rollouts} max_keep_tokens={args.max_keep_tokens} "
        f"target_kept={args.target_kept} (existing={kept_existing}, todo_pool={len(todo)})",
        flush=True,
    )
    if args.dry_run or kept_existing >= args.target_kept:
        return

    sem = asyncio.Semaphore(args.concurrency)
    file_lock = asyncio.Lock()
    status_path = out_dir / "live_status.json"
    in_flight: dict[str, dict[str, Any]] = {}
    stats = {
        "done": 0,
        "kept": kept_existing,
        "failed": 0,
        "slop": 0,
        "eff_counts": Counter(),
        "tok_sum": 0,
        "med_sum": 0,
        "m_sum": 0,
    }
    t0 = time.time()

    def write_live_status(phase: str = "generating") -> None:
        try:
            snap = {
                "phase": phase,
                "url": args.url,
                "started_at": t0,
                "updated_at": time.time(),
                "target_kept": args.target_kept,
                "thinking_ret_target": args.thinking_ret,
                "m_target": args.m_target,
                "max_rollouts": args.max_rollouts,
                "max_keep_tokens": args.max_keep_tokens,
                "concurrency": args.concurrency,
                "in_flight": dict(in_flight),
            }
            tmp = status_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(snap, indent=1), encoding="utf-8")
            tmp.replace(status_path)
        except Exception:
            pass

    def on_progress(jid: str, info: dict[str, Any]) -> None:
        in_flight[jid] = info
        write_live_status("generating")

    write_live_status("stock_thinking_ret")
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(None, connect=30.0),
        limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
    ) as client:
        await generate_thinking_retention(
            client, sem, args.url, args.model, args.thinking_ret, ret_path, bench, args.seed
        )
        write_live_status("generating")

        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        for j in todo:
            q.put_nowait(j)

        async def worker() -> None:
            while True:
                async with file_lock:
                    if stats["kept"] >= args.target_kept:
                        return
                try:
                    job = q.get_nowait()
                except asyncio.QueueEmpty:
                    return
                status, payload = await solve_order_stats(
                    job, client, sem, args.url, args.model,
                    args.m_target, args.max_rollouts, args.max_keep_tokens,
                    on_progress=on_progress,
                )
                async with file_lock:
                    in_flight.pop(job["id"], None)
                    stats["done"] += 1
                    if status == "keep" and payload is not None:
                        if stats["kept"] < args.target_kept:
                            dpo_rec = payload.pop("_dpo_pair", None)
                            with out_path.open("a", encoding="utf-8") as f:
                                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
                            if dpo_rec is not None:
                                with dpo_path.open("a", encoding="utf-8") as df:
                                    df.write(json.dumps(dpo_rec, ensure_ascii=False) + "\n")
                            stats["kept"] += 1
                            m = payload["meta"]
                            stats["eff_counts"][payload["effort"]] += 1
                            stats["tok_sum"] += m["completion_tokens"]
                            stats["med_sum"] += m["median_tok"]
                            stats["m_sum"] += m["m_valid"]
                            el = time.time() - t0
                            avg_win = stats["tok_sum"] // max(1, stats["kept"] - kept_existing)
                            avg_med = stats["med_sum"] // max(1, stats["kept"] - kept_existing)
                            avg_m = stats["m_sum"] / max(1, stats["kept"] - kept_existing)
                            print(
                                f"[{stats['kept']}/{args.target_kept} kept | {el/60:.1f}m | fail={stats['failed']} slop={stats['slop']}] "
                                f"{job['id']} e={payload['effort']} m={m['m_valid']}/{m['rollouts_at_win']} "
                                f"win={m['completion_tokens']}t (med={m['median_tok']}t, {m['compression_ratio']:.2f}x) | "
                                f"AVG win={avg_win}t vs med={avg_med}t (m={avg_m:.1f}) effs={dict(stats['eff_counts'])}",
                                flush=True,
                            )
                    elif status == "easy_slop":
                        with slop_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(payload) + "\n")
                        stats["slop"] += 1
                    else:
                        with fail_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(payload) + "\n")
                        stats["failed"] += 1
                    write_live_status("generating")
                q.task_done()

        # Run ~3 seats per problem (10 workers @ 32 concurrency) to eliminate idle gaps between batches
        n_workers = max(4, min(10, (args.concurrency + 2) // 3))
        await asyncio.gather(*(worker() for _ in range(n_workers)))
        write_live_status("complete")

    print(
        f"[v3-factory] COMPLETE kept={stats['kept']}/{args.target_kept} "
        f"fail={stats['failed']} easy_slop_dropped={stats['slop']} effs={dict(stats['eff_counts'])} -> {out_path}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000/v1")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--out-dir", default=str(WORK / "v3_traces"))
    ap.add_argument("--n-lc-hard", type=int, default=480)
    ap.add_argument("--n-math-hard", type=int, default=350)
    ap.add_argument("--n-mit-proc", type=int, default=170)
    ap.add_argument("--max-per-template", type=int, default=30, help="Max instances per procedural template (e.g. 3 -> 21 diverse rows across all 7 templates)")
    ap.add_argument("--native-high-frac", type=float, default=0.20)
    ap.add_argument("--m-target", type=int, default=25, help="Target valid passes per problem (m=25 -> E[q]=3.8%%, P(<=5%%)=72%%)")
    ap.add_argument("--max-rollouts", type=int, default=40, help="Hard rollout ceiling per problem at winning rung")
    ap.add_argument("--max-keep-tokens", type=int, default=10000, help="Hard token cap on kept traces")
    ap.add_argument("--target-kept", type=int, default=500, help="Stop cleanly once this many certified hard problems are kept")
    ap.add_argument("--thinking-ret", type=int, default=150)
    ap.add_argument("--concurrency", type=int, default=12, help="Global concurrent requests across both Stock rings via StarGate")
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
