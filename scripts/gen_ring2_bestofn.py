#!/usr/bin/env python3
"""Ring Two 'Scrumdiddlyupmcios' Best-of-N Verified Trace Generator (100% MIT / Apache-2.0).

Targets Ring Two (stock depth=1, http://127.0.0.1:18092) to generate the highest-IQ,
cleanest, zero-contamination training buckets specifically tailored to recurrent-depth loops:

  1. Best-of-4 Verified `LeetCode Hard & Medium` (Apache-2.0, disjoint from Ring One IDs):
     Samples k=4 completions per problem, executes full Python test suites in subprocesses
     measuring runtime (ms), filters out repetition loops, and selects the objectively BEST
     passing trace (fastest + sharpest reasoning above a healthy >=180-tok floor for think rows).
  2. Best-of-4 Verified `OpenR1-Math-220k` Hard Olympiad Math (Apache-2.0, disjoint from Ring One):
     Samples k=4 completions per problem, verifies exact normalized answer match, filters out
     repetition spirals, and picks the cleanest, most concise verified reasoning trace.
  3. Best-of-3 Synthetic State-Tracking & Code-Execution Tracing Puzzles (100% MIT, 0% contam):
     Programmatically generated stateful Python programs (bitmask FSMs, monotonic stacks,
     DP grids, modular recurrences, graph traversals) with exact Python-executed ground truth.
  4. Verified Multi-Turn `run_python` Tool-Use Debugging Trajectories (`--source agent:...` schema):
     Model is given a coding/algorithmic task + OpenAI `run_python` tool, writes & executes code
     via real tool calls, inspects stdout/stderr, iterates if needed, and passes unit tests!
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
from collections import defaultdict
from pathlib import Path

import httpx
import pyarrow.parquet as pq

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import gen_ring1_traces as G1  # noqa: E402


def has_repetition_spiral(text: str, ngram: int = 8, max_repeats: int = 4) -> bool:
    words = re.findall(r"\S+", text)
    if len(words) < ngram * max_repeats:
        return False
    counts: dict[tuple[str, ...], int] = defaultdict(int)
    for i in range(len(words) - ngram + 1):
        g = tuple(words[i : i + ngram])
        counts[g] += 1
        if counts[g] >= max_repeats:
            return True
    return False


def verify_leetcode_timed(item: dict, content: str, timeout_s: float = 5.0) -> tuple[bool, float]:
    code = G1.extract_python_code(content)
    if not code or "def " not in code:
        return False, 9999.0
    prefix = item.get("prompt") or ""
    test_code = item.get("test") or ""
    entry_point = item.get("entry_point") or ""
    if not test_code or not entry_point:
        return False, 9999.0
    script = f"{prefix}\n\n{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(script)
        tmp_path = tf.name
    t0 = time.perf_counter()
    try:
        res = subprocess.run([sys.executable, "-I", tmp_path], capture_output=True, timeout=timeout_s, text=True)
        return res.returncode == 0, (time.perf_counter() - t0) * 1000.0
    except Exception:
        return False, 9999.0
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def run_sandbox_python(code: str, timeout_s: float = 3.0) -> str:
    """Execute short tool-call Python snippet in isolated subprocess and return stdout/stderr."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        tmp_path = tf.name
    try:
        res = subprocess.run([sys.executable, "-I", tmp_path], capture_output=True, timeout=timeout_s, text=True)
        out = (res.stdout or "") + (("\nSTDERR:\n" + res.stderr) if res.stderr else "")
        out = out.strip() or "(no output)"
        return out[:1500]
    except subprocess.TimeoutExpired:
        return "ERROR: execution timed out after 3s"
    except Exception as e:
        return f"ERROR: {e}"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def generate_synthetic_trace_puzzles(n: int, seed: int) -> list[dict]:
    """Generate fresh, never-seen stateful Python execution-tracing puzzles with exact ground truth."""
    rng = random.Random(seed)
    puzzles = []
    for i in range(n):
        kind = i % 4
        if kind == 0:
            # Stateful bitmask + modular FSM
            mod = rng.choice([97, 101, 127, 251, 997])
            arr = [rng.randint(1, 30) for _ in range(rng.randint(8, 13))]
            code = (
                f"def run():\n"
                f"    arr = {arr}\n"
                f"    acc, mask = 1, 0\n"
                f"    for idx, x in enumerate(arr):\n"
                f"        if (x ^ idx) & 1:\n"
                f"            acc = (acc * (x + 2) + idx) % {mod}\n"
                f"            mask ^= (1 << (x % 6))\n"
                f"        else:\n"
                f"            acc = (acc + x * (idx + 1) + bin(mask).count('1')) % {mod}\n"
                f"            mask = ((mask << 1) | (acc & 1)) & 63\n"
                f"    return acc * 100 + mask\n"
                f"print(run())\n"
            )
        elif kind == 1:
            # Monotonic stack / sliding transform
            arr = [rng.randint(1, 25) for _ in range(rng.randint(8, 12))]
            k = rng.randint(2, 4)
            code = (
                f"def run():\n"
                f"    a = {arr}\n"
                f"    st, total = [], 0\n"
                f"    for i, v in enumerate(a):\n"
                f"        while st and st[-1][0] >= v:\n"
                f"            pv, pi = st.pop()\n"
                f"            total += (pv - v) * (i - pi)\n"
                f"        st.append((v, i))\n"
                f"        if len(st) > {k}:\n"
                f"            total -= st.pop(0)[0]\n"
                f"    return total + sum(v for v, _ in st)\n"
                f"print(run())\n"
            )
        elif kind == 2:
            # 2D DP grid with parity rule
            R, C = rng.randint(4, 5), rng.randint(4, 5)
            grid = [[rng.randint(1, 9) for _ in range(C)] for _ in range(R)]
            code = (
                f"def run():\n"
                f"    g = {grid}\n"
                f"    R, C = len(g), len(g[0])\n"
                f"    dp = [[0]*C for _ in range(R)]\n"
                f"    for r in range(R):\n"
                f"        for c in range(C):\n"
                f"            if r == 0 and c == 0:\n"
                f"                dp[r][c] = g[0][0]\n"
                f"            elif r == 0:\n"
                f"                dp[r][c] = dp[0][c-1] + g[0][c]\n"
                f"            elif c == 0:\n"
                f"                dp[r][c] = dp[r-1][0] + g[r][0]\n"
                f"            else:\n"
                f"                best = max(dp[r-1][c], dp[r][c-1]) if (r + c) % 2 == 0 else min(dp[r-1][c], dp[r][c-1])\n"
                f"                dp[r][c] = best + g[r][c]\n"
                f"    return dp[R-1][C-1]\n"
                f"print(run())\n"
            )
        else:
            # Coupled recurrence with memoized branching
            n_val = rng.randint(9, 13)
            a_c, b_c = rng.randint(2, 5), rng.randint(1, 4)
            mod = rng.choice([997, 1009, 2027])
            code = (
                f"def run():\n"
                f"    memo = {{0: 1, 1: {a_c}, 2: {a_c + b_c}}}\n"
                f"    def f(n):\n"
                f"        if n in memo: return memo[n]\n"
                f"        if n % 2 == 0:\n"
                f"            v = ({a_c} * f(n - 1) - f(n // 2) + n) % {mod}\n"
                f"        else:\n"
                f"            v = (f(n - 1) + {b_c} * f(n - 2) + f(n // 2)) % {mod}\n"
                f"        memo[n] = v\n"
                f"        return v\n"
                f"    return f({n_val})\n"
                f"print(run())\n"
            )
        gt = run_sandbox_python(code).strip()
        if not gt.lstrip("-").isdigit():
            continue
        p = rng.random()
        effort = "high" if p < 0.55 else "low"
        prompt = (
            "Trace the following Python program carefully without skipping steps and compute its exact printed output.\n\n"
            f"```python\n{code.strip()}\n```\n\n"
            "Put only the final integer inside \\boxed{}."
        )
        puzzles.append({
            "id": f"syntrace_{seed}_{i}",
            "bucket": "syntrace",
            "difficulty": f"kind_{kind}",
            "prompt": prompt,
            "effort": effort,
            "k": 3,
            "max_tokens": 4096 if effort == "high" else 2560,
            "meta": {"answer": gt},
        })
    return puzzles


def pick_best_candidate(candidates: list[dict], min_think_chars: int = 500) -> dict | None:
    """Objectively select the cleanest, fastest, concise verified candidate without premature </think>."""
    valid = [c for c in candidates if c["ok"] and not has_repetition_spiral(c["reasoning"] + "\n" + c["content"])]
    if not valid:
        return None
    # Prefer candidates with healthy reasoning length (>= min_think_chars) so we never train premature </think>,
    # then sort by (runtime_bucket_ms, total_tokens) to reward fast algorithms + crisp thinking!
    healthy = [c for c in valid if len(c["reasoning"]) >= min_think_chars]
    pool = healthy if healthy else valid
    pool.sort(key=lambda c: (int(c.get("runtime_ms", 0.0) // 100), c["comp_tokens"]))
    return pool[0]


RUN_PY_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Execute a Python 3 snippet and return stdout/stderr to verify logic or test edge cases.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python 3 source code to run."}
                },
                "required": ["code"],
            },
        },
    }
]


async def run_tool_trajectory(client: httpx.AsyncClient, model: str, job: dict) -> dict | None:
    """Run a verified multi-turn `run_python` agent trajectory on a coding problem."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a disciplined software engineer. Use the `run_python` tool to test your "
                "implementation on tricky edge cases before giving your final verified Python solution."
            ),
        },
        {"role": "user", "content": job["prompt"]},
    ]
    used_tool = False
    for turn in range(4):
        body = {
            "model": model,
            "messages": messages,
            "tools": RUN_PY_TOOL,
            "max_tokens": 3072,
            "temperature": 0.6,
            "top_p": 0.95,
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": job["effort"]},
        }
        try:
            resp = await client.post("/v1/chat/completions", json=body)
            resp.raise_for_status()
            d = resp.json()
        except Exception:
            return None
        choice = d["choices"][0]
        msg = choice["message"]
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        tool_calls = msg.get("tool_calls") or []
        if choice.get("finish_reason") not in ("stop", "tool_calls"):
            return None

        asst = {"role": "assistant", "content": content}
        if reasoning:
            asst["reasoning_content"] = reasoning
        if tool_calls:
            # Normalize tool_calls for dsv41_turns schema
            norm_calls = []
            for tc in tool_calls:
                fn = tc.get("function") or {}
                args_str = fn.get("arguments") or "{}"
                try:
                    parsed = json.loads(args_str)
                    if not isinstance(parsed, dict):
                        return None
                except Exception:
                    return None
                norm_calls.append({
                    "id": tc.get("id") or f"call_{turn}",
                    "type": "function",
                    "function": {"name": fn.get("name", "run_python"), "arguments": json.dumps(parsed)},
                })
            asst["tool_calls"] = norm_calls
            messages.append(asst)
            for tc in norm_calls:
                used_tool = True
                code_arg = json.loads(tc["function"]["arguments"]).get("code", "")
                out = await asyncio.to_thread(run_sandbox_python, str(code_arg))
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": tc["function"]["name"],
                    "content": out,
                })
            continue

        messages.append(asst)
        if not used_tool:
            return None
        ok, rt_ms = await asyncio.to_thread(verify_leetcode_timed, job["meta"], content)
        if ok and not has_repetition_spiral(reasoning + "\n" + content):
            return {
                "id": f"agent_{job['id']}",
                "source": "leetcode_agent_ring2",
                "repo": None,
                "task_id": job["id"],
                "effort": G1.EFFORT_NUM[job["effort"]],
                "split": "train",
                "tools": RUN_PY_TOOL,
                "messages": messages,
                "runtime_ms": round(rt_ms, 1),
            }
        return None
    return None


async def run_all(args) -> None:
    data_dir = Path(args.datasets)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sup_path = out_dir / "ring2_bestofn_verified.jsonl"
    agent_path = out_dir / "ring2_agent_verified.jsonl"
    seen_path = out_dir / "ring2_attempted_ids.txt"
    stats_path = out_dir / "ring2_gen_stats.json"

    done_ids: set[str] = set()
    if seen_path.exists():
        done_ids = {l.strip() for l in seen_path.read_text().split("\n") if l.strip()}
    # Also exclude IDs already queued on Ring One so both rings cover strictly disjoint problems!
    r1_seen = Path(str(_REPO_ROOT / "ring1_traces/ring1_attempted_ids.txt"))
    r1_ids = {l.strip() for l in r1_seen.read_text().split("\n") if l.strip()} if r1_seen.exists() else set()

    idx = G1.build_decontam_index(data_dir / "decontam")
    rng = random.Random(args.seed)

    # Build Ring Two Best-of-N jobs (Hard/Medium LeetCode + Hard OpenR1-Math + Synthetic State-Tracing)
    bon_jobs = []
    lc_rows = [json.loads(l) for l in (data_dir / "leetcode/LeetCodeDataset-train.jsonl").read_text().split("\n") if l.strip()]
    lc_hard_med = [
        r for r in lc_rows
        if r.get("difficulty") in ("Hard", "Medium")
        and r.get("test") and r.get("entry_point") and r.get("query")
        and f"lc_{r['task_id']}" not in r1_ids
        and f"bon_lc_{r['task_id']}" not in done_ids
        and len(r["query"]) <= 4500
    ]
    rng.shuffle(lc_hard_med)
    # Prioritize Hard first!
    lc_hard_med.sort(key=lambda r: 0 if r.get("difficulty") == "Hard" else 1)

    lc_added = 0
    agent_jobs = []
    for r in lc_hard_med:
        if lc_added >= args.n_leetcode_bon + args.n_agent:
            break
        if idx.hits(r["query"], None, 0.2):
            continue
        effort = "high" if rng.random() < 0.65 else "low"
        if len(agent_jobs) < args.n_agent and f"agent_lc_{r['task_id']}" not in done_ids:
            agent_jobs.append({
                "id": f"lc_{r['task_id']}",
                "bucket": "agent_lc",
                "prompt": r["query"],
                "effort": effort,
                "meta": {"prompt": r.get("prompt", ""), "test": r["test"], "entry_point": r["entry_point"]},
            })
        elif lc_added - len(agent_jobs) < args.n_leetcode_bon:
            bon_jobs.append({
                "id": f"bon_lc_{r['task_id']}",
                "bucket": "bon_leetcode",
                "difficulty": r.get("difficulty", "Hard"),
                "prompt": r["query"],
                "effort": effort,
                "k": args.k_coding,
                "max_tokens": 5120 if effort == "high" else 3072,
                "meta": {"prompt": r.get("prompt", ""), "test": r["test"], "entry_point": r["entry_point"]},
            })
        lc_added += 1

    # Hard OpenR1-Math Best-of-4
    m_rows = pq.read_table(data_dir / "openr1_math/all/default-00000-of-00010.parquet").to_pylist()
    rng.shuffle(m_rows)
    m_added = 0
    for i, r in enumerate(m_rows):
        if m_added >= args.n_math_bon:
            break
        jid = f"bon_math_{r.get('uuid', i)}"
        if f"openr1_{r.get('uuid', i)}" in r1_ids or jid in done_ids:
            continue
        prob = (r.get("problem") or "").strip()
        ans = (r.get("answer") or "").strip()
        sol = (r.get("solution") or "").strip()
        if not prob or not ans or len(prob) > 1400 or len(sol) > 3000 or len(ans) > 24:
            continue
        if G1.parse_number(ans) is None and not re.fullmatch(r"[A-Za-z0-9\\{}\^\-_/\(\)\+\*\.]+", G1.norm_math_str(ans)):
            continue
        if idx.hits(prob, None, 0.2):
            continue
        effort = "high" if rng.random() < 0.65 else "low"
        bon_jobs.append({
            "id": jid,
            "bucket": "bon_math",
            "difficulty": r.get("source", "olympiad"),
            "prompt": f"{prob}\n\nSolve step by step clearly and put your final answer inside \\boxed{{}}.",
            "effort": effort,
            "k": args.k_math,
            "max_tokens": 5120 if effort == "high" else 3072,
            "meta": {"answer": ans},
        })
        m_added += 1

    # Synthetic State-Tracking Puzzles (Best-of-3)
    syn_jobs = [j for j in generate_synthetic_trace_puzzles(args.n_syntrace, args.seed + 77) if j["id"] not in done_ids]
    bon_jobs.extend(syn_jobs)
    rng.shuffle(bon_jobs)

    print(
        f"[ring2] jobs: bon_lc={sum(j['bucket']=='bon_leetcode' for j in bon_jobs)} (k={args.k_coding}), "
        f"bon_math={sum(j['bucket']=='bon_math' for j in bon_jobs)} (k={args.k_math}), "
        f"syntrace={len(syn_jobs)} (k=3), agent_tool={len(agent_jobs)}",
        flush=True,
    )

    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    stats = defaultdict(int)
    t0 = time.perf_counter()

    limits = httpx.Limits(max_connections=args.concurrency + 4, max_keepalive_connections=args.concurrency + 4)
    async with httpx.AsyncClient(base_url=args.base_url, timeout=httpx.Timeout(240.0), limits=limits) as client:
        async def sample_once(job: dict, temp: float) -> dict:
            async with sem:
                body = {
                    "model": args.model,
                    "messages": [{"role": "user", "content": job["prompt"]}],
                    "max_tokens": job["max_tokens"],
                    "temperature": temp,
                    "top_p": 0.95,
                    "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": job["effort"]},
                }
                try:
                    resp = await client.post("/v1/chat/completions", json=body)
                    resp.raise_for_status()
                    d = resp.json()
                except Exception:
                    return {"ok": False, "comp_tokens": 0, "content": "", "reasoning": "", "runtime_ms": 9999.0}
                ch = d["choices"][0]
                msg = ch["message"]
                content = (msg.get("content") or "").strip()
                reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
                comp_toks = int((d.get("usage") or {}).get("completion_tokens", 0))
                ok, rt_ms = False, 0.0
                if ch.get("finish_reason") == "stop" and content and reasoning:
                    if job["bucket"] == "bon_leetcode":
                        ok, rt_ms = await asyncio.to_thread(verify_leetcode_timed, job["meta"], content)
                    else:
                        ok = G1.verify_math(job["meta"]["answer"], content)
                return {
                    "ok": ok,
                    "comp_tokens": comp_toks,
                    "content": content,
                    "reasoning": reasoning,
                    "runtime_ms": rt_ms,
                }

        async def run_bon(job: dict) -> None:
            temps = [0.6, 0.75, 0.85, 0.95][: job["k"]]
            cands = await asyncio.gather(*(sample_once(job, tp) for tp in temps))
            best = pick_best_candidate(cands)
            pass_cnt = sum(1 for c in cands if c["ok"])
            tok_sum = sum(c["comp_tokens"] for c in cands)
            async with lock:
                stats["problems_done"] += 1
                stats["samples_total"] += len(cands)
                stats["completion_tokens"] += tok_sum
                stats[f"{job['bucket']}_att"] += 1
                with seen_path.open("a") as sf:
                    sf.write(job["id"] + "\n")
                if best is not None:
                    stats["kept"] += 1
                    stats[f"{job['bucket']}_kept"] += 1
                    rec = {
                        "id": job["id"],
                        "source": f"{job['bucket']}_ring2",
                        "difficulty": job["difficulty"],
                        "effort": G1.EFFORT_NUM[job["effort"]],
                        "pass_rate_k": f"{pass_cnt}/{len(cands)}",
                        "selected_tokens": best["comp_tokens"],
                        "messages": [
                            {"role": "user", "content": job["prompt"]},
                            {
                                "role": "assistant",
                                "content": best["content"],
                                "reasoning_content": best["reasoning"],
                            },
                        ],
                    }
                    with sup_path.open("a") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if stats["problems_done"] % 10 == 0 or stats["problems_done"] == len(bon_jobs) + len(agent_jobs):
                    dt = time.perf_counter() - t0
                    tps = stats["completion_tokens"] / max(dt, 1e-6)
                    summary = dict(stats, elapsed_s=round(dt, 1), agg_tok_s=round(tps, 1))
                    stats_path.write_text(json.dumps(summary, indent=2) + "\n")
                    print(
                        f"[ring2] {stats['problems_done']}/{len(bon_jobs)+len(agent_jobs)} kept={stats['kept']} "
                        f"(lc={stats['bon_leetcode_kept']}/{stats['bon_leetcode_att']} "
                        f"math={stats['bon_math_kept']}/{stats['bon_math_att']} "
                        f"syn={stats['syntrace_kept']}/{stats['syntrace_att']} "
                        f"agent={stats['agent_lc_kept']}/{stats['agent_lc_att']}) {tps:.1f} tok/s",
                        flush=True,
                    )

        async def run_agent(job: dict) -> None:
            async with sem:
                res = await run_tool_trajectory(client, args.model, job)
            async with lock:
                stats["problems_done"] += 1
                stats["agent_lc_att"] += 1
                with seen_path.open("a") as sf:
                    sf.write(f"agent_{job['id']}\n")
                if res is not None:
                    stats["kept"] += 1
                    stats["agent_lc_kept"] += 1
                    with agent_path.open("a") as f:
                        f.write(json.dumps(res, ensure_ascii=False) + "\n")

        # Run bounded wave of problems concurrently (so k=4 samples fill concurrency=12 cleanly!)
        prob_sem = asyncio.Semaphore(max(2, args.concurrency // 3))

        async def bounded_bon(j):
            async with prob_sem:
                await run_bon(j)

        await asyncio.gather(
            *(bounded_bon(j) for j in bon_jobs),
            *(run_agent(j) for j in agent_jobs),
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=_os.environ.get("RING2_BASE_URL", "http://127.0.0.1:18092"))
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--datasets", default=str(_REPO_ROOT / "datasets"))
    ap.add_argument("--out", default=str(_REPO_ROOT / "ring2_traces"))
    ap.add_argument("--n-leetcode-bon", type=int, default=160)
    ap.add_argument("--n-math-bon", type=int, default=140)
    ap.add_argument("--n-syntrace", type=int, default=120)
    ap.add_argument("--n-agent", type=int, default=80)
    ap.add_argument("--k-coding", type=int, default=4)
    ap.add_argument("--k-math", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
