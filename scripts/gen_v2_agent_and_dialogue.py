#!/usr/bin/env python3
"""Dual-Ring v2 Multi-Turn `run_python` Agent + Gentle Point-by-Point Dialogue Generator (100% MIT / Apache-2.0).

Designed to run in parallel alongside `gen_v2_adaptive_bon.py` to saturate remaining Spark ring seats:
  1. 200 fresh unseen Hard/Medium LeetCode multi-turn `run_python` tool-use trajectories
     (write -> execute -> inspect traceback/failing test -> fix -> pass 100% unit tests!).
     Highest `loop_state_gain` leverage bucket in recurrent-depth SFT!
  2. 60 gentle 3-turn Point-by-Point collaborative engineering/debugging dialogues
     (raises findings one at a time cleanly instead of dumping a 12-point essay in turn 1;
     saved with ZERO system-prompt crutch so conversational pacing becomes a natural instinct).

100% MIT / Apache-2.0 (LeetCodeDataset Apache-2.0 + original prompts + stock DeepSeek-V4.1-Flash-1017 CED=2560).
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

TOOL_SYSTEM = (
    "You are a disciplined, concise software engineer. Use the `run_python` tool to test your "
    "implementation on tricky edge cases before giving your final verified Python 3 solution in one ```python``` block."
)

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

PBP_ASSISTANT_SYS = (
    "You are a sharp, collaborative senior engineer having a natural back-and-forth conversation. "
    "Do NOT dump every issue, caveat, or option at once. Raise your MOST important finding or recommendation first "
    "in 2-4 crisp sentences (45-130 words), and end with one short question to check alignment before moving to the next point. "
    "Zero filler openers ('Great question!'), zero recaps ('In summary...'), zero AI cliches."
)

PBP_USER_SYS = (
    "You are an experienced developer collaborating with an AI assistant. Respond naturally in 1-2 short sentences "
    "(12-35 words): react to their point, answer their question, and invite the next finding or step."
)

FILLER_RE = re.compile(
    r"^\s*(?:great question|certainly|absolutely|sure thing|of course|let's dive in|let's break this down)",
    flags=re.IGNORECASE,
)

# 60 realistic multi-turn engineering / architecture / debugging / 3D-CAD / ML scenarios
PBP_SEEDS: list[tuple[str, str]] = [
    ("debug", "My FastAPI endpoint takes 4 seconds under 20 concurrent users even though the Postgres query runs in 3ms locally. Where should we look first?"),
    ("debug", "Our PyTorch training loss suddenly turns NaN around step 400 with BF16 mixed precision. Let's troubleshoot this step by step."),
    ("debug", "My Docker build on Apple Silicon succeeds, then crashes with `exec format error` when deployed to our Linux cluster. Can you help me trace what's going on?"),
    ("debug", "Our Redis cache hit rate dropped from 94% to 18% right after a routine deploy. Let's narrow down the cause."),
    ("debug", "My vLLM server OOMs during CUDA graph capture on a 3-node TP3 cluster, even though weights fit with 30 GB to spare."),
    ("debug", "Our React dashboard gets sluggish after staying open for 20 minutes—feels like a memory leak. Walk me through checking it."),
    ("debug", "My SSH tunnel to our remote GPU box keeps silently freezing after 15 minutes of idle time."),
    ("debug", "Our SQLite database throws `database is locked` whenever two background workers write at the same time."),
    ("debug", "My `build123d` enclosure STL prints fine except the snap-fit lid is 0.4mm too tight and cracks when pressed on."),
    ("debug", "Our CI test suite passes locally every time but flakes 30% of the time in GitHub Actions."),
    ("arch", "We want to serve both a base model and a LoRA-adapted looped model from one vLLM engine without doubling VRAM. How should we think about the design?"),
    ("arch", "We're deciding whether to move our 40 GB analytics table from Postgres to DuckDB or ClickHouse. Help me weigh this."),
    ("arch", "I'm building a local job queue for long-running ML evaluations on 2 home servers. Should I use Redis, SQLite, or just files?"),
    ("arch", "We need to add rate limiting to a public inference API without adding noticeable latency. What's the cleanest approach?"),
    ("arch", "Our monolithic Python service is hitting 80k LOC and deploys feel risky. Should we split it into microservices or keep a modular monolith?"),
    ("arch", "We want to add structured JSON tool-calling to our internal agent harness. What's the most important design choice to get right first?"),
    ("arch", "I'm setting up automated nightly backups for a 4 TB home lab NVMe array. Let's design a simple, reliable plan."),
    ("arch", "We're planning a v2 training dataset for our recurrent-depth adapter—trying to balance coding IQ, math, and concise style."),
    ("arch", "Should our multi-agent workflow communicate over a shared SQLite event log, HTTP webhooks, or an in-memory message bus?"),
    ("arch", "I want to build a small browser dashboard to monitor live training curves from a local JSONL log. Keep it super clean."),
    ("review", "I just wrote a Python script that spawns 32 threads to hash 50,000 files and writes results into a shared dict. Anything jump out at you?"),
    ("review", "We're storing user session tokens in `localStorage` and checking them on every API call. Worth revisiting?"),
    ("review", "My coworker proposed replacing all our SQL joins with application-side Python loops so the queries stay 'simpler'. Sanity-check this with me."),
    ("review", "Our retry loop does `time.sleep(1)` up to 20 times on HTTP 500s across 100 workers. Let's review the risks."),
    ("review", "We're using `pickle` to cache preprocessed ML feature dicts on a shared NFS mount. Any concerns?"),
    ("review", "I'm thinking of catching `Exception` at the top of every worker task and logging only `str(e)` so jobs never crash."),
    ("review", "We currently use `SELECT *` in our ORM models and serialize the whole row to JSON in our API responses."),
    ("review", "My Dockerfile copies the entire repo first and runs `pip install -r requirements.txt` afterward. Any quick wins?"),
    ("review", "We're benchmarking a new GPU kernel by running it once and timing `time.time()` around the Python call."),
    ("review", "Our frontend polls `/api/status` every 500ms from every open tab without backoff."),
    ("perf", "Our single-user LLM decode throughput is stuck at 35 tok/s on a 256 GB/s bandwidth chip with 20 GB active weights. Are we leaving speed on the table?"),
    ("perf", "Copying 300 GB of safetensors over 10 GbE LAN with `rsync -avz` is only getting 45 MB/s. What should we check first?"),
    ("perf", "My Python JSONL loader takes 22 seconds to read a 400 MB file and uses 4 GB of RAM. Let's speed it up."),
    ("perf", "Our Postgres `ORDER BY created_at DESC LIMIT 20` query with a `WHERE status = 'active'` filter takes 1.8 seconds on 5M rows."),
    ("perf", "My CUDA kernel has great occupancy on paper but achieves only 18% of peak memory bandwidth. Where do we start profiling?"),
    ("perf", "MLX training on Apple Silicon is spilling to swap intermittently during large gradient accumulation steps."),
    ("perf", "Our Next.js landing page has a 4.2s LCP on mobile even though the API is fast."),
    ("perf", "Our 3D printer prints strong PETG parts, but stringing and blobs are ruining the interior screw bosses."),
    ("perf", "My `pytest` suite takes 6 minutes because every test spins up a fresh Postgres container."),
    ("perf", "Our DuckDB query over 400 tiny Parquet files on SSD is slower than expected."),
    ("plan", "I want to build a small 2D survival game in HTML5 Canvas over a weekend—help me scope v0.1 cleanly so I actually finish."),
    ("plan", "We're migrating our team's scattered Markdown notes into a searchable local LLM wiki. Let's plan the rollout one step at a time."),
    ("plan", "I want to run an A/B benchmark comparing our new LoRA adapter against stock on LiveCodeBench without fooling ourselves."),
    ("plan", "We're open-sourcing an internal inference patch series to a major upstream repo. How should we structure the PR so maintainers love it?"),
    ("plan", "I want to design a 3D-printable desk mount for two mini PCs with clean cable routing and airflow."),
    ("plan", "We need to safely upgrade our 3-node GPU inference cluster to a new container build with zero unplanned downtime."),
    ("plan", "I'm teaching a junior engineer how to debug distributed NCCL hangs without panicking. Where should we start?"),
    ("plan", "We want to add automatic 13-gram benchmark decontamination to our synthetic data pipeline before publishing."),
    ("plan", "I'm building a personal finance CSV analyzer in Python that flags recurring subscriptions and anomalies."),
    ("plan", "We want to cut our cloud GPU bill in half without slowing down our daily fine-tuning iteration loop."),
    ("ml", "Our LoRA training loss drops fast, but validation NLL flattens after step 150. Let's diagnose why."),
    ("ml", "We're seeing a reasoning model get stuck inside `<think>` tags until it hits `max_tokens` on long coding sessions."),
    ("ml", "Should we train our adapter on `Best-of-16` synthetic traces from the base model or mix in traces from an external frontier model?"),
    ("ml", "Our synthetic math generator keeps producing verbose 3,000-token traces even for simple algebra problems."),
    ("ml", "How should we set our KL penalty weight so our SFT adapter improves coding without hurting general chat?"),
    ("ml", "We noticed our 12-row validation probe dipped slightly at step 75 while training loss kept falling—should we panic?"),
    ("ml", "We're deciding between rank 16 across all 8 linear layers vs rank 32 on just the 5 fused-friendly layers."),
    ("ml", "How do we know when our Best-of-N search has hit diminishing returns on a hard problem?"),
    ("ml", "Our multi-turn agent eval passes unit tests 65% of the time, mostly failing when it doesn't inspect edge cases."),
    ("ml", "We want to use our newly trained looped model to generate harder v2 training data without causing model collapse."),
]


def norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def shingles_13(text: str) -> set[tuple[str, ...]]:
    w = norm_words(text)
    return {tuple(w[i : i + 13]) for i in range(len(w) - 12)} if len(w) >= 13 else set()


def load_decontam_shingles() -> set[tuple[str, ...]]:
    s: set[tuple[str, ...]] = set()
    for p in sorted((DS / "decontam/lcb").glob("*.jsonl")):
        for line in p.read_text().split("\n"):
            if not line.strip():
                continue
            r = json.loads(line)
            s |= shingles_13(r.get("question_content", "") + " " + r.get("question_title", ""))
    for sub, col in (("humanevalplus", "prompt"), ("mbppplus", "prompt")):
        for p in sorted((DS / "decontam" / sub).rglob("*.parquet")):
            for row in pq.read_table(p).to_pylist():
                s |= shingles_13(str(row.get(col, "")))
    return s


def load_used_ids(out_dir: Path) -> set[str]:
    used: set[str] = set()
    for p in (
        WORK / "ring1_traces/ring1_attempted_ids.txt",
        WORK / "ring2_traces/ring2_attempted_ids.txt",
        WORK / "v2_traces/v2_attempted_ids.txt",
        out_dir / "v2_agent_attempted_ids.txt",
    ):
        if p.is_file():
            for line in p.read_text().split("\n"):
                if line.strip():
                    used.add(line.strip())
    return used


def run_python_snippet(code: str, timeout_s: float = 5.0) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        tmp = tf.name
    try:
        res = subprocess.run([sys.executable, tmp], capture_output=True, text=True, timeout=timeout_s)
        out = (res.stdout + ("\nSTDERR:\n" + res.stderr if res.stderr else "")).strip()
        if len(out) > 1200:
            out = out[:1200] + "\n...[truncated]"
        return f"exit_code={res.returncode}\n{out or '(no output)'}"
    except subprocess.TimeoutExpired:
        return "exit_code=-1\nTimeoutExpired (>5s)"
    except Exception as e:
        return f"exit_code=-1\nError: {e}"
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def verify_leetcode(code: str, test_code: str, entry_point: str, timeout_s: float = 8.0) -> bool:
    if not code or not test_code:
        return False
    preamble = (
        "from typing import List, Dict, Set, Tuple, Optional, Any\n"
        "from collections import defaultdict, deque, Counter, OrderedDict\n"
        "import heapq, bisect, math, itertools, functools, operator, re, string, sys\n"
        "from functools import lru_cache, cache\n"
        "sys.setrecursionlimit(20000)\n"
    )
    script = f"{preamble}\n{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(script)
        tmp = tf.name
    try:
        res = subprocess.run([sys.executable, tmp], capture_output=True, timeout=timeout_s)
        return res.returncode == 0
    except Exception:
        return False
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def extract_python_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return blocks[-1].strip() if blocks else None


async def run_all(args) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_agent = out_dir / "v2_agent_verified.jsonl"
    out_pbp = out_dir / "v2_point_by_point.jsonl"
    att_file = out_dir / "v2_agent_attempted_ids.txt"

    endpoints = [u.strip() for u in args.base_urls.split(",") if u.strip()]
    per_ring = args.concurrency_per_ring
    limits = httpx.Limits(max_connections=per_ring + 4, max_keepalive_connections=per_ring + 4)
    clients = [httpx.AsyncClient(base_url=u, timeout=httpx.Timeout(240.0), limits=limits) for u in endpoints]
    sems = [asyncio.Semaphore(per_ring) for _ in endpoints]
    rr = 0
    rr_lock = asyncio.Lock()

    async def call_llm(messages: list[dict], *, max_tokens: int, temp: float, think: bool, effort: str = "high", tools: list[dict] | None = None) -> dict | None:
        nonlocal rr
        async with rr_lock:
            best = max(range(len(sems)), key=lambda i: (sems[i]._value, -((i - rr) % len(sems))))
            rr = (best + 1) % len(sems)
            client, sem = clients[best], sems[best]
        async with sem:
            body: dict = {
                "model": args.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temp,
                "top_p": 0.95,
                "chat_template_kwargs": (
                    {"enable_thinking": True, "reasoning_effort": effort} if think else {"enable_thinking": False}
                ),
            }
            if tools:
                body["tools"] = tools
            try:
                resp = await client.post("/v1/chat/completions", json=body)
                resp.raise_for_status()
                d = resp.json()
            except Exception:
                return None
        ch = d["choices"][0]
        if ch.get("finish_reason") not in ("stop", "tool_calls"):
            return None
        msg = ch["message"]
        return {
            "content": (msg.get("content") or "").strip(),
            "reasoning": (msg.get("reasoning_content") or msg.get("reasoning") or "").strip(),
            "tool_calls": msg.get("tool_calls") or [],
        }

    # --- PART 1: 60 Gentle 3-Turn Point-by-Point Conversational Dialogues ---
    async def run_pbp() -> None:
        if out_pbp.is_file() and sum(1 for _ in out_pbp.open()) >= len(PBP_SEEDS) - 5:
            print("[v2-pbp] already generated, skipping", flush=True)
            return
        t0 = time.perf_counter()
        kept_pbp: list[dict] = []

        async def gen_dialogue(idx: int, cat: str, opener: str) -> None:
            # Generate 3 user->assistant turns; score Best-of-3 on each assistant turn for tight point-by-point pacing
            clean_hist: list[dict] = [{"role": "user", "content": opener}]
            for turn in range(3):
                asst_msgs = [{"role": "system", "content": PBP_ASSISTANT_SYS}, *clean_hist]
                use_think = (turn == 0 and idx % 3 == 0)
                cands = await asyncio.gather(*(
                    call_llm(asst_msgs, max_tokens=768 if use_think else 320, temp=0.55 + 0.15 * j, think=use_think, effort="low")
                    for j in range(3)
                ))
                valid = []
                for c in cands:
                    if not c or not c["content"]:
                        continue
                    txt = c["content"]
                    wc = len(txt.split())
                    if wc < 30 or wc > 155 or FILLER_RE.search(txt) or txt.count("\n- ") > 3 or "in summary" in txt.lower():
                        continue
                    # Sweet spot: ~60-110 words, crisp single-point focus, ends cleanly or with 1 question
                    q_bonus = 25 if (turn < 2 and "?" in txt[-180:]) else 0
                    sc = abs(wc - 82) - q_bonus
                    valid.append((sc, c))
                if not valid:
                    return
                best = min(valid, key=lambda x: x[0])[1]
                asst_msg: dict = {"role": "assistant", "content": best["content"]}
                if use_think and best["reasoning"]:
                    asst_msg["reasoning_content"] = best["reasoning"]
                clean_hist.append(asst_msg)

                if turn < 2:
                    # Simulate concise natural user follow-up
                    u_hist = [{"role": "system", "content": PBP_USER_SYS}]
                    for m in clean_hist:
                        role = "assistant" if m["role"] == "user" else "user"
                        u_hist.append({"role": role, "content": m["content"]})
                    u_resp = await call_llm(u_hist, max_tokens=120, temp=0.7, think=False)
                    if not u_resp or not u_resp["content"] or len(u_resp["content"].split()) > 50:
                        return
                    clean_hist.append({"role": "user", "content": u_resp["content"]})

            kept_pbp.append({
                "id": f"v2_pbp_{cat}_{idx:03d}",
                "source": f"v2_point_by_point_{cat}",
                "license": "MIT",
                "turns": 3,
                "effort": 50 if (idx % 3 == 0) else None,
                "messages": clean_hist,  # ZERO system prompt crutch!
            })

        await asyncio.gather(*(gen_dialogue(i, c, p) for i, (c, p) in enumerate(PBP_SEEDS)))
        kept_pbp.sort(key=lambda r: r["id"])
        with out_pbp.open("w") as f:
            for r in kept_pbp:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[v2-pbp] DONE: {len(kept_pbp)}/{len(PBP_SEEDS)} 3-turn point-by-point dialogues ({time.perf_counter()-t0:.1f}s)", flush=True)

    # --- PART 2: 200 Fresh Multi-Turn `run_python` Agent Debugging Traces ---
    async def run_agents() -> None:
        bench = load_decontam_shingles()
        used = load_used_ids(out_dir)
        pool = []
        for line in (DS / "leetcode/LeetCodeDataset-train.jsonl").read_text().split("\n"):
            if not line.strip():
                continue
            r = json.loads(line)
            tid = f"lc_{r['task_id']}"
            if tid in used or f"bon_{tid}" in used or f"agent_{tid}" in used:
                continue
            if r.get("difficulty") not in ("Hard", "Medium"):
                continue
            q = (r.get("problem_description") or "").strip()
            if not q or not r.get("test") or not r.get("entry_point"):
                continue
            if bool(shingles_13(q) & bench):
                continue
            pool.append(r)
        rng = random.Random(args.seed)
        # Prioritize Hard + Medium mix
        hard = [r for r in pool if r.get("difficulty") == "Hard"]
        med = [r for r in pool if r.get("difficulty") == "Medium"]
        rng.shuffle(hard)
        rng.shuffle(med)
        picked = hard[: min(len(hard), args.n_agent // 2)] + med[: max(0, args.n_agent - min(len(hard), args.n_agent // 2))]
        rng.shuffle(picked)
        print(f"[v2-agent] built {len(picked)} fresh multi-turn run_python agent jobs", flush=True)

        wlock = asyncio.Lock()
        done_n, kept_n = 0, 0
        t0 = time.perf_counter()

        async def run_one(r: dict) -> None:
            nonlocal done_n, kept_n
            tid = f"lc_{r['task_id']}"
            prompt = (
                f"{r['problem_description'].strip()}\n\n"
                f"Starter template:\n```python\n{(r.get('starter_code') or '').strip()}\n```\n"
                f"Use `run_python` to test edge cases before returning your final ```python``` solution."
            )
            msgs: list[dict] = [{"role": "system", "content": TOOL_SYSTEM}, {"role": "user", "content": prompt}]
            used_tool = False
            passed = False

            for step in range(4):
                res = await call_llm(msgs, max_tokens=3072, temp=0.6, think=True, effort="high", tools=RUN_PY_TOOL)
                if not res:
                    break
                content, reasoning, tool_calls = res["content"], res["reasoning"], res["tool_calls"]
                asst_m: dict = {"role": "assistant", "content": content}
                if reasoning:
                    asst_m["reasoning_content"] = reasoning

                if tool_calls and step < 3:
                    norm_calls = []
                    bad = False
                    for tc in tool_calls:
                        fn = tc.get("function") or {}
                        try:
                            parsed = json.loads(fn.get("arguments") or "{}")
                            if not isinstance(parsed, dict):
                                bad = True
                                break
                        except Exception:
                            bad = True
                            break
                        norm_calls.append({
                            "id": tc.get("id") or f"call_{step}",
                            "type": "function",
                            "function": {"name": fn.get("name", "run_python"), "arguments": json.dumps(parsed)},
                        })
                    if bad or not norm_calls:
                        break
                    asst_m["tool_calls"] = norm_calls
                    msgs.append(asst_m)
                    for tc in norm_calls:
                        used_tool = True
                        code_arg = json.loads(tc["function"]["arguments"]).get("code", "")
                        out = await asyncio.to_thread(run_python_snippet, str(code_arg))
                        msgs.append({
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": tc["function"]["name"],
                            "content": out,
                        })
                    continue

                if not content:
                    break
                msgs.append(asst_m)
                code = extract_python_code(content)
                if code:
                    ok = await asyncio.to_thread(verify_leetcode, code, r["test"], r["entry_point"])
                    if ok:
                        passed = True
                        break
                break

            async with wlock:
                done_n += 1
                with att_file.open("a") as fa:
                    fa.write(tid + "\n")
                if passed and used_tool:
                    kept_n += 1
                    rec = {
                        "id": f"v2_agent_{tid}",
                        "source": f"v2_agent_leetcode_{r.get('difficulty','med').lower()}",
                        "license": "Apache-2.0 + MIT",
                        "difficulty": r.get("difficulty"),
                        "tools": RUN_PY_TOOL,
                        "effort": 75,
                        "messages": msgs,
                    }
                    with out_agent.open("a") as fo:
                        fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if done_n % 10 == 0 or done_n == len(picked):
                    print(f"[v2-agent] {done_n}/{len(picked)} verified_tool_kept={kept_n} ({time.perf_counter()-t0:.1f}s)", flush=True)

        await asyncio.gather(*(run_one(r) for r in picked))
        print(f"[v2-agent] DONE: {kept_n}/{len(picked)} verified multi-turn agent traces", flush=True)

    try:
        await asyncio.gather(run_pbp(), run_agents())
    finally:
        for c in clients:
            await c.aclose()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-urls", default="http://127.0.0.1:18091,http://127.0.0.1:18092")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--out", default=str(WORK / "v2_traces"))
    ap.add_argument("--n-agent", type=int, default=200)
    ap.add_argument("--concurrency-per-ring", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
