#!/usr/bin/env python3
"""100% MIT-licensed On-Policy Multi-Effort Verified Trace Factory for v3.

Generates strictly ON-POLICY, native DeepSeek-V4.1 verified traces with ZERO synthetic
rewriting and ZERO heuristics that penalize authentic self-correction ("Wait...", etc.).

How it achieves tighter, higher-IQ thinking without distribution drift:
  - Runs a natural escalating multi-effort portfolio per problem (default `--portfolio 25:2,50:3,75:3`):
      * Stage 1 (`Effort 25`, 2 rollouts): if the looped model solves it cleanly in low-effort
        native thinking, we capture a naturally concise passing trace!
      * Stage 2 (`Effort 50`, 3 rollouts): tried if Stage 1 had <2 passes (or always with `--full-portfolio`).
      * Stage 3 (`Effort 75`, 3 rollouts): rescues genuinely hard tasks that need deep thinking.
  - Strictly preserves each winning trace's TRUE `effort` tag (25 / 50 / 75) so the chat template
    and KL anchor stay 100% aligned with stock DeepSeek-V4.1!
  - Hygiene filter ONLY rejects true pathological failures (empty output, unclosed code fence,
    5x identical 48-char repetition loops) — NEVER penalizes natural self-correction.
  - Among deterministically verified passing rollouts, selects the shortest authentic passing trace.
  - Optional `--stock-url` + `--stock-frac` mixes stock T=1 anchor traces to prevent drift.
  - Crash-safe and resumable.

License: MIT.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_finance_trading import verify_finance_task
from gen_gamedev import verify_gamedev_task
from gen_silent_multihop import verify_silent_multihop


def has_repetition_loop(text: str) -> bool:
    """Reject only true pathological repetition loops (5+ identical 48-char chunks)."""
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


def is_hygiene_ok(content: str, reasoning: str, mode: str) -> tuple[bool, str]:
    if not (content or "").strip():
        return False, "empty_content"
    if (content or "").count("```") % 2 == 1:
        return False, "unclosed_fence"
    if has_repetition_loop(content) or has_repetition_loop(reasoning):
        return False, "repetition_loop"
    if mode == "think" and len((reasoning or "").strip()) < 40:
        return False, "too_short_reasoning"
    return True, "ok"


def verify_task(task: dict[str, Any], content: str) -> tuple[bool, str]:
    dom = task.get("domain", "")
    if dom == "finance_trading":
        return verify_finance_task(task, content)
    if dom == "gamedev":
        return verify_gamedev_task(task, content)
    return verify_silent_multihop(task, content)


def parse_portfolio(spec: str) -> list[tuple[int, int]]:
    """Parse e.g. '25:2,50:3,75:3' -> [(25, 2), (50, 3), (75, 3)]."""
    stages: list[tuple[int, int]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        eff_s, k_s = part.split(":")
        stages.append((int(eff_s), int(k_s)))
    if not stages:
        raise ValueError(f"Empty portfolio spec: {spec!r}")
    return stages


async def sample_one(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    effort: int,
    enable_thinking: bool,
) -> tuple[str, str, int]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "top_p": 0.95,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {
            "enable_thinking": enable_thinking,
            "reasoning_effort": effort,
        },
    }
    resp = await client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload)
    resp.raise_for_status()
    data = resp.json()
    msg = data["choices"][0]["message"]
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    out_toks = int((data.get("usage") or {}).get("completion_tokens") or 0)
    return content, reasoning, out_toks


async def process_task(
    sem: asyncio.Semaphore,
    client: httpx.AsyncClient,
    task: dict[str, Any],
    endpoint_url: str,
    endpoint_tag: str,
    model: str,
    portfolio: list[tuple[int, int]],
    max_tokens: int,
    full_portfolio: bool,
) -> dict[str, Any] | None:
    mode = task.get("mode", "think")
    enable_thinking = (mode != "direct")
    passing: list[tuple[int, int, str, str, int, str]] = []  # (out_toks, effort, content, reasoning, out_toks, vmsg)
    attempts = 0
    stage_stats: list[str] = []

    for eff, k_n in portfolio:
        async with sem:
            coros = [
                sample_one(
                    client,
                    endpoint_url,
                    model,
                    task["prompt"],
                    temperature=0.6 if j == 0 else 0.85,
                    max_tokens=max_tokens,
                    effort=eff,
                    enable_thinking=enable_thinking,
                )
                for j in range(k_n)
            ]
            results = await asyncio.gather(*coros, return_exceptions=True)

        attempts += k_n
        stage_pass = 0
        for r in results:
            if isinstance(r, Exception):
                continue
            content, reasoning, out_toks = r
            hyg_ok, _ = is_hygiene_ok(content, reasoning, mode)
            if not hyg_ok:
                continue
            ok, vmsg = await asyncio.to_thread(verify_task, task, content)
            if ok:
                stage_pass += 1
                # Pure natural shortest-passing ranking (true completion tokens, falling back to char len)
                rank_key = out_toks if out_toks > 0 else (len(content) + len(reasoning))
                passing.append((rank_key, eff, content, reasoning, out_toks, vmsg))

        stage_stats.append(f"e{eff}:{stage_pass}/{k_n}")
        # Escalation early-exit: if this tighter effort already yielded >=1 clean deterministic pass
        # (and --full-portfolio isn't requested), stop escalating to heavier efforts!
        if not full_portfolio and len(passing) >= 1:
            break

    if not passing:
        return None

    # Pick strictly the shortest authentic passing rollout across all passing candidates
    passing.sort(key=lambda x: x[0])
    _, win_eff, best_content, best_reasoning, out_toks, vmsg = passing[0]
    asst_msg: dict[str, Any] = {"role": "assistant", "content": best_content}
    if enable_thinking and best_reasoning:
        asst_msg["reasoning_content"] = best_reasoning

    return {
        "id": task["id"],
        "source": f"v3_{task.get('domain', 'proc')}_{task.get('family', 'task')}",
        "mode": mode,
        "effort": win_eff if enable_thinking else None,
        "license": "MIT",
        "messages": [
            {"role": "user", "content": task["prompt"]},
            asst_msg,
        ],
        "meta": {
            "generator_endpoint": endpoint_tag,
            "winning_effort": win_eff,
            "portfolio_trace": ",".join(stage_stats),
            "pass_rate": f"{len(passing)}/{attempts}",
            "completion_tokens": out_toks,
            "reasoning_chars": len(best_reasoning),
            "content_chars": len(best_content),
            "verify_msg": vmsg,
        },
    }


async def run_factory(args: argparse.Namespace) -> None:
    prompts_path = Path(args.prompts)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fail_path = out_path.with_suffix(".frontier_fails.jsonl")
    portfolio = parse_portfolio(args.portfolio)

    done_ids: set[str] = set()
    for p in (out_path, fail_path):
        if p.is_file():
            for line in p.read_text().splitlines():
                if line.strip():
                    done_ids.add(json.loads(line)["id"])

    tasks = [json.loads(ln) for ln in prompts_path.read_text().splitlines() if ln.strip()]
    todo = [t for t in tasks if t["id"] not in done_ids]
    if args.limit > 0:
        todo = todo[: args.limit]

    print(
        f"[v3-factory] loaded={len(tasks)} already_done={len(done_ids)} todo={len(todo)} "
        f"portfolio={portfolio} full_portfolio={args.full_portfolio} "
        f"primary={args.url} stock={args.stock_url or 'none'} stock_frac={args.stock_frac}",
        flush=True,
    )
    if args.dry_run or not todo:
        return

    rng = random.Random(args.seed)
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.time()
    kept = 0
    failed = 0

    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=15.0)) as client:
        for i, task in enumerate(todo, 1):
            use_stock = bool(args.stock_url) and (rng.random() < args.stock_frac)
            ep_url = args.stock_url if use_stock else args.url
            ep_tag = "stock_anchor" if use_stock else "v2_looped"

            row = await process_task(
                sem=sem,
                client=client,
                task=task,
                endpoint_url=ep_url,
                endpoint_tag=ep_tag,
                model=args.model,
                portfolio=portfolio,
                max_tokens=args.max_tokens,
                full_portfolio=args.full_portfolio,
            )
            if row is not None:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1
                m = row["meta"]
                status = (
                    f"KEEP (win=e{m['winning_effort']}, {m['portfolio_trace']}, "
                    f"{ep_tag}, {m['completion_tokens']} tok)"
                )
            else:
                with fail_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"id": task["id"], "domain": task.get("domain"), "family": task.get("family")}) + "\n")
                failed += 1
                status = f"FAIL (0 pass across {args.portfolio}, {ep_tag})"
            elapsed = time.time() - t0
            print(f"[{i}/{len(todo)} | {elapsed:.0f}s] {task['id']}: {status}", flush=True)

    print(f"[v3-factory] DONE kept={kept} failed={failed} out={out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="v3 On-Policy Multi-Effort Verified Trace Factory (100% MIT)")
    ap.add_argument("--prompts", required=True, help="Input prompt pack JSONL from generate_v3_prompts.py")
    ap.add_argument("--out", required=True, help="Output verified trace JSONL")
    ap.add_argument("--url", default="http://127.0.0.1:18092/v1", help="Primary OpenAI-compatible vLLM endpoint")
    ap.add_argument("--stock-url", default="", help="Optional secondary stock endpoint (e.g. Ring 1) for anchor mixing")
    ap.add_argument("--stock-frac", type=float, default=0.30, help="Fraction of prompts routed to --stock-url when set")
    ap.add_argument("--model", default="deepseek-v4.1-flash", help="Served model name")
    ap.add_argument(
        "--portfolio",
        default="25:2,50:3,75:3",
        help="Escalating native effort:rollouts stages (e.g. '25:2,50:3,75:3')",
    )
    ap.add_argument(
        "--full-portfolio",
        action="store_true",
        help="Run all portfolio stages instead of stopping on the first passing effort (picks shortest overall)",
    )
    ap.add_argument("--max-tokens", type=int, default=8192, help="Max completion tokens")
    ap.add_argument("--concurrency", type=int, default=4, help="Concurrent requests")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap for smoke tests (0=all)")
    ap.add_argument("--seed", type=int, default=20260304)
    ap.add_argument("--dry-run", action="store_true", help="Validate config and print plan without querying")
    args = ap.parse_args()
    asyncio.run(run_factory(args))


if __name__ == "__main__":
    main()
