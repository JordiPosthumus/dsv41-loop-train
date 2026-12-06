#!/usr/bin/env python3
"""100% On-Policy Long-Chain Verified Reasoning Generator (`12k–28k` tokens, MIT).

Closes the long-horizon calibration gap vs. R5-A (`16k–30k` proofs) so Wilks brevity
training never teaches an artificial length ceiling on brutal Olympiad / AtCoder-tier
problems.

Sources (all 100% decontaminated, MIT/Apache-2.0):
  1. `v2_traces/ultra_frontier_ids.jsonl` (hard LC/Math that needed >12k tokens)
  2. `v2_traces/frontier_hard_ids.jsonl` (hard LC/Math that failed under 5k caps)

Strict Policy & Quality Gates:
  - 100% On-Policy Stock DeepSeek-V4.1-Flash-1017 (`reasoning_effort="high"` (75) or `"max"` (100))
  - `finish_reason == "stop"` REQUIRED (zero cap-hit truncations)
  - `min_tokens <= completion_tokens <= max_tokens` (default `12,000..28,000`)
  - Non-empty `<think>` reasoning + non-empty final answer + anti-repetition check
  - 100% deterministic execution verification (`verify_leetcode` or exact `verify_math`)
  - Among passing long traces for a prompt, keeps the cleanest/shortest passing `>= min_tokens`!
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

WORK = Path(str(_WS_ROOT / "dsv41-loop-train"))
sys.path.insert(0, str(WORK / "scripts"))
from gen_v2_adaptive_bon import extract_python_code, is_clean_gradeable_math, verify_leetcode, verify_math  # noqa: E402

DEFAULT_OUT = WORK / "v3_traces" / "v3_long_chain_verified.jsonl"


def _has_rep_loop(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 24]
    if len(lines) < 20:
        return False
    return (len(set(lines)) / len(lines)) < 0.45


def load_candidate_jobs(out_path: Path) -> list[dict[str, Any]]:
    done_ids: set[str] = set()
    if out_path.is_file():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done_ids.add(str(json.loads(ln).get("raw_id") or json.loads(ln).get("id")))
                except Exception:
                    pass
    seen: set[str] = set()
    jobs: list[dict[str, Any]] = []
    for fn in ("ultra_frontier_ids.jsonl", "frontier_hard_ids.jsonl"):
        p = WORK / "v2_traces" / fn
        if not p.is_file():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            rid = str(r.get("id") or "")
            if not rid or rid in seen or rid in done_ids:
                continue
            if r.get("kind") == "math" and not is_clean_gradeable_math(str(r.get("answer") or "")):
                continue
            seen.add(rid)
            jobs.append(r)
    # Prioritize LeetCode Hard first, then Olympiad Math
    jobs.sort(key=lambda r: (0 if r.get("kind") == "leetcode" else 1, 0 if r.get("difficulty") == "Hard" else 1))
    return jobs


async def sample_long(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    job: dict[str, Any],
    sem: asyncio.Semaphore,
    temp: float,
    eff_str: str,
    eff_num: int,
    max_tokens: int,
    min_tokens: int,
) -> dict[str, Any] | None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": job["prompt"]}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 0.95,
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": eff_str},
    }
    async with sem:
        try:
            resp = await client.post(f"{url.rstrip('/')}/chat/completions", json=payload, timeout=1800.0)
            if resp.status_code != 200:
                return None
            data = resp.json()
        except Exception:
            return None
    ch = (data.get("choices") or [{}])[0]
    if ch.get("finish_reason") != "stop":
        return None
    msg = ch.get("message") or {}
    content = str(msg.get("content") or "").strip()
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    tok = int((data.get("usage") or {}).get("completion_tokens") or 0)
    if not content or len(reasoning) < 200 or tok < min_tokens or tok > max_tokens:
        return None
    if _has_rep_loop(reasoning) or _has_rep_loop(content):
        return None
    if job["kind"] == "leetcode":
        code = extract_python_code(content)
        ok, _ = await asyncio.to_thread(verify_leetcode, code or "", job["test"], job["entry_point"])
    else:
        ok = verify_math(content, job["answer"])
    if not ok:
        return None
    return {
        "content": content,
        "reasoning": reasoning,
        "effort": eff_num,
        "tok": tok,
    }


async def main_async(args: argparse.Namespace) -> None:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    jobs = load_candidate_jobs(out_path)
    existing = sum(1 for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()) if out_path.is_file() else 0

    limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)
    async with httpx.AsyncClient(limits=limits) as client:
        mr = await client.get(f"{args.url.rstrip('/')}/models", timeout=15.0)
        mr.raise_for_status()
        model = args.model or mr.json()["data"][0]["id"]
        print(
            f"[v3-long] url={args.url} model={model} existing={existing}/{args.target} "
            f"pool={len(jobs)} tok_range=[{args.min_tokens}..{args.max_tokens}] conc={args.concurrency}",
            flush=True,
        )
        sem = asyncio.Semaphore(args.concurrency)
        kept = existing
        t0 = time.time()
        specs = [
            (0.75, "high", 75),
            (0.85, "high", 75),
            (0.75, "max", 100),
            (0.85, "max", 100),
        ][: args.k]

        for idx, job in enumerate(jobs):
            if kept >= args.target:
                break
            res = await asyncio.gather(*[
                sample_long(client, args.url, model, job, sem, tp, es, en, args.max_tokens, args.min_tokens)
                for tp, es, en in specs
            ])
            passed = [r for r in res if r is not None]
            if not passed:
                continue
            passed.sort(key=lambda r: r["tok"])
            best = passed[0]
            row = {
                "id": f"v3_long_{job['id']}",
                "raw_id": job["id"],
                "source": "v3_long_chain_verified",
                "kind": job["kind"],
                "mode": "think",
                "effort": best["effort"],
                "license": job.get("license", "MIT"),
                "model": model,
                "completion_tokens": best["tok"],
                "rollouts_passed": len(passed),
                "messages": [
                    {"role": "user", "content": job["prompt"]},
                    {"role": "assistant", "content": best["content"], "reasoning_content": best["reasoning"]},
                ],
            }
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1
            print(
                f"[v3-long] {kept:2d}/{args.target} ({time.time()-t0:6.1f}s) | {job['id'][:36]:36s} "
                f"e={best['effort']} tok={best['tok']} pass={len(passed)}/{len(specs)}",
                flush=True,
            )
    print(f"[v3-long] DONE: kept={kept}/{args.target}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18091/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--target", type=int, default=18)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--min-tokens", type=int, default=12000)
    ap.add_argument("--max-tokens", type=int, default=28000)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
