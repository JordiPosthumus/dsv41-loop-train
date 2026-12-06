#!/usr/bin/env python3
"""v2 Long-Horizon 12k Frontier Solver (100% MIT-clean).

Takes every ultra-hard problem in `v2_traces/frontier_hard_ids.jsonl` that failed 0/32 at the 5,120-token
budget and gives stock DeepSeek-V4.1-Flash-1017 full long-horizon runway (`max_tokens=12288`) across
`reasoning_effort="high"` (75) and `"max"` (100) (Best-of-4).

Any problem cracked and 100% verified (exact math or full LeetCode unit tests) becomes a genuine,
ultra-high-surprise long-horizon MIT thinking trace — closing the length-horizon gap vs. ShareAlike
long traces without touching a single ShareAlike row!

Problems that STILL go 0/4 even at 12,288 tokens are logged to `ultra_frontier_ids.jsonl` as pure
self-play targets for our trained MIT T=3 loop adapter.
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
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
from gen_v2_adaptive_bon import extract_python_code, is_clean_gradeable_math, verify_leetcode, verify_math  # noqa: E402

WORK = Path(str(_WS_ROOT / "dsv41-loop-train"))
DEFAULT_DIR = WORK / "v2_traces"


async def run_long_horizon(args: argparse.Namespace) -> None:
    d = Path(args.dir)
    in_path = d / "frontier_hard_ids.jsonl"
    out_ok = d / "v2_long_horizon_verified.jsonl"
    out_ultra = d / "ultra_frontier_ids.jsonl"
    att_path = d / "v2_long_horizon_attempted_ids.txt"

    if not in_path.is_file():
        raise SystemExit(f"Missing {in_path}")

    attempted = set(att_path.read_text().splitlines()) if att_path.is_file() else set()
    raw_jobs = [json.loads(l) for l in in_path.read_text().splitlines() if l.strip()]
    # Deduplicate by id
    seen: set[str] = set()
    jobs: list[dict] = []
    skipped_messy = 0
    for r in raw_jobs:
        rid = str(r["id"])
        if rid in seen or rid in attempted:
            continue
        if r.get("kind") == "math" and not is_clean_gradeable_math(str(r.get("answer") or "")):
            skipped_messy += 1
            continue
        seen.add(rid)
        jobs.append(r)
    # Prioritize 100% unit-tested LeetCode Hard/Med FIRST, then clean integer/algebraic Olympiad Math
    jobs.sort(key=lambda r: (0 if r.get("kind") == "leetcode" else 1, 0 if r.get("difficulty") == "Hard" else 1))
    print(f"[v2-lh32k] filtered {len(jobs)} clean gradeable frontier jobs (skipped {skipped_messy} messy multi-part math)", flush=True)

    if args.limit > 0:
        jobs = jobs[: args.limit]

    urls = [u.strip().rstrip("/") for u in args.base_urls.split(",") if u.strip()]
    limits = httpx.Limits(max_connections=args.concurrency_per_ring * 4 + 4, max_keepalive_connections=args.concurrency_per_ring * 4)
    clients = [httpx.AsyncClient(base_url=u, timeout=httpx.Timeout(1200.0), limits=limits) for u in urls]
    sems = [asyncio.Semaphore(args.concurrency_per_ring) for _ in urls]
    job_sem = asyncio.Semaphore(len(urls) * max(1, args.concurrency_per_ring))
    lock = asyncio.Lock()
    stats = Counter()
    t0 = time.perf_counter()

    specs = [
        (0.70, "high", 75),
        (0.85, "high", 75),
        (0.75, "max", 100),
        (0.90, "max", 100),
    ][: args.k]

    async def one_rollout(ring_i: int, job: dict, temp: float, eff_str: str, eff_num: int) -> dict:
        client, sem = clients[ring_i], sems[ring_i]
        body: dict[str, Any] = {
            "model": args.model,
            "messages": [{"role": "user", "content": job["prompt"]}],
            "max_tokens": args.max_tokens,
            "temperature": temp,
            "top_p": 0.95,
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": eff_str},
        }
        async with sem:
            try:
                resp = await client.post("/v1/chat/completions", json=body)
                resp.raise_for_status()
                data = resp.json()
            except Exception:
                return {"ok": False, "tok": 0}
        msg = data["choices"][0]["message"]
        content = (msg.get("content") or "").strip()
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        tok = int((data.get("usage") or {}).get("completion_tokens") or 0)
        if not content:
            return {"ok": False, "tok": tok}
        if job["kind"] == "leetcode":
            code = extract_python_code(content)
            ok, rt = await asyncio.to_thread(verify_leetcode, code or "", job["test"], job["entry_point"])
            return {"ok": ok, "rt": rt, "content": content, "reasoning": reasoning, "effort": eff_num, "tok": tok}
        ok = verify_math(content, job["answer"])
        return {"ok": ok, "rt": 0.0, "content": content, "reasoning": reasoning, "effort": eff_num, "tok": tok}

    async def process_job(idx: int, job: dict) -> None:
        async with job_sem:
            res = await asyncio.gather(
                *(one_rollout((idx + j) % len(clients), job, tp, es, en) for j, (tp, es, en) in enumerate(specs))
            )
        passed = [r for r in res if r.get("ok")]
        tot_tok = sum(r.get("tok", 0) for r in res)

        async with lock:
            stats["done"] += 1
            stats["tokens"] += tot_tok
            if args.limit == 0:
                with att_path.open("a") as f:
                    f.write(str(job["id"]) + "\n")
            if passed:
                # Pick cleanest concise verified winner (least bloat among verified solutions)
                passed.sort(key=lambda r: len(r["reasoning"]) + len(r["content"]))
                best = passed[0]
                asst: dict[str, Any] = {"role": "assistant", "content": best["content"]}
                if best["reasoning"]:
                    asst["reasoning_content"] = best["reasoning"]
                rec = {
                    "id": f"{job['id']}_lh12k",
                    "raw_id": job.get("raw_id"),
                    "source": f"v2_long_horizon_12k_{job['kind']}",
                    "license": job.get("license", "MIT"),
                    "difficulty": job.get("difficulty", "Hard"),
                    "effort": best["effort"],
                    "rollouts_tried": len(res),
                    "rollouts_passed": len(passed),
                    "completion_tokens": best["tok"],
                    "messages": [{"role": "user", "content": job["prompt"]}, asst],
                }
                with out_ok.open("a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["kept"] += 1
                stats[f"kept_{job['kind']}"] += 1
            else:
                if args.limit == 0:
                    with out_ultra.open("a") as f:
                        f.write(json.dumps({**job, "lh12k_failed": len(res)}, ensure_ascii=False) + "\n")
                stats["ultra_failed"] += 1

            el = max(time.perf_counter() - t0, 0.1)
            print(
                f"[v2-lh12k] {stats['done']}/{len(jobs)} kept={stats['kept']} "
                f"(math={stats['kept_math']} lc={stats['kept_leetcode']}) "
                f"ultra_0_of_4={stats['ultra_failed']} {stats['tokens']/el:.1f} tok/s",
                flush=True,
            )

    print(
        f"[v2-lh12k] launching {len(jobs)} frontier jobs (k={len(specs)}, max_tokens={args.max_tokens}) "
        f"across {len(urls)} rings (conc={args.concurrency_per_ring}/ring)",
        flush=True,
    )
    await asyncio.gather(*(process_job(i, j) for i, j in enumerate(jobs)))
    for c in clients:
        await c.aclose()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    ap.add_argument("--base-urls", default="http://127.0.0.1:18091,http://127.0.0.1:18092")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--concurrency-per-ring", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    asyncio.run(run_long_horizon(args))


if __name__ == "__main__":
    main()
