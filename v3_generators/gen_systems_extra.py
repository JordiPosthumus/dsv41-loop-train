#!/usr/bin/env python3
"""Standalone MIT Systems Multi-Language Trace Factory (TypeScript, Rust, C++20, C11).

Recovers high-difficulty MIT systems tasks (verified locally via Node 22 native TS,
rustc --edition=2021 --test -D warnings, clang++ -std=c++20 ASan+UBSan, and
clang -std=c11 ASan+UBSan) that exceed a 10k rollout ceiling or need a higher
16k ceiling at authentic Stock DeepSeek-V4.1-Flash-1017 `e=75`.

Writes strictly to isolated files (`v3_systems_extra_verified.jsonl` and
`v3_systems_extra_dpo.jsonl`) so it has zero contention with Ring 1 or Ring 2 Codeforces.

License: MIT.
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

WORK = Path(str(_WS_ROOT / "dsv41-loop-train"))
V3_DIR = WORK / "v3_generators"
sys.path.insert(0, str(V3_DIR))

from c11_verifier import verify_c11_task  # noqa: E402
from multilang_verifier import verify_multilang_task  # noqa: E402

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def has_rep_loop(text: str) -> bool:
    if not text or len(text) < 400:
        return False
    seen: Counter[str] = Counter()
    for i in range(0, len(text) - 48, 48):
        chunk = text[i : i + 48].strip()
        if len(chunk) >= 24:
            seen[chunk] += 1
            if seen[chunk] >= 5:
                return True
    return False


def is_hygiene_ok(content: str, reasoning: str) -> tuple[bool, str]:
    if not (content or "").strip():
        return False, "empty_content"
    if (content or "").count("```") % 2 == 1:
        return False, "unclosed_fence"
    if len((reasoning or "").strip()) < 100:
        return False, "too_short_reasoning"
    if CJK_RE.search(content or "") or CJK_RE.search(reasoning or ""):
        return False, "cjk_bleed"
    if has_rep_loop(content) or has_rep_loop(reasoning):
        return False, "rep_loop"
    return True, "ok"


def verify_task(task: dict[str, Any], content: str) -> tuple[bool, str, float]:
    if task["kind"] == "c11":
        return verify_c11_task(task, content)
    return verify_multilang_task(task, content)


def load_tasks(skip_ids: set[str]) -> list[dict[str, Any]]:
    ml_p = V3_DIR / "out" / "v3_multilang_prompts.jsonl"
    c11_p = V3_DIR / "out" / "v3_c11_prompts.jsonl"
    by_kind: dict[str, list[dict[str, Any]]] = {"ts": [], "rust": [], "cpp20": [], "c11": []}
    if ml_p.is_file():
        for ln in ml_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            t = json.loads(ln)
            tid = f"v3_{t['id']}"
            if tid in skip_ids:
                continue
            t["_full_id"] = tid
            by_kind.setdefault(t["kind"], []).append(t)
    if c11_p.is_file():
        for ln in c11_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            t = json.loads(ln)
            tid = f"v3_{t['id']}"
            if tid in skip_ids:
                continue
            t["kind"] = "c11"
            t["_full_id"] = tid
            by_kind["c11"].append(t)
    # Priority order: TypeScript -> Rust -> C++20 -> C11 for maximum multi-language breadth!
    return by_kind["ts"] + by_kind["rust"] + by_kind["cpp20"] + by_kind["c11"]


async def sample_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    model: str,
    prompt: str,
    effort: int,
    max_tokens: int,
) -> tuple[str, str, int, str] | None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 1.0,
        "top_p": 0.95,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {
            "enable_thinking": True,
            "reasoning_effort": effort,
        },
    }
    async with sem:
        for attempt in range(2):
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
                print(f"[sys-warn] ReadTimeout (e={effort}, cap={max_tokens}) -> dropping without retry", flush=True)
                return None
            except Exception as exc:
                print(f"[sys-warn] err attempt {attempt+1}/2: {type(exc).__name__}: {exc}", flush=True)
                await asyncio.sleep(3.0)
    return None


async def solve_one(
    task: dict[str, Any],
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    args: argparse.Namespace,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str]:
    tid = task["_full_id"]
    passing: list[tuple[int, float, str, str, str]] = []
    longest_fail: tuple[int, str, str, str] | None = None
    fail_reasons: Counter[str] = Counter()
    tried = 0

    while len(passing) < args.m_target and tried < args.max_rollouts:
        if tried >= 4 and len(passing) == 0:
            break
        batch = min(args.max_rollouts - tried, min(4, max(2, args.m_target - len(passing))))
        futs = [
            asyncio.create_task(
                sample_one(client, sem, args.url, args.model, task["prompt"], args.effort, args.max_tokens)
            )
            for _ in range(batch)
        ]
        try:
            for fut in asyncio.as_completed(futs):
                r = await fut
                tried += 1
                if r is None:
                    fail_reasons["http_err"] += 1
                    continue
                content, reasoning, out_toks, fr = r
                if fr != "stop" or out_toks <= 0 or out_toks > args.max_tokens:
                    print(f"  [{tid}] shot={tried} SKIP toks={out_toks} fr={fr}", flush=True)
                    fail_reasons[f"fr_{fr}"] += 1
                    if fr == "length" and reasoning and len(reasoning) > 64 and not CJK_RE.search(reasoning):
                        if longest_fail is None or out_toks > longest_fail[0]:
                            longest_fail = (out_toks, content, reasoning, "length_cap")
                    continue
                hyg_ok, hwhy = is_hygiene_ok(content, reasoning)
                if not hyg_ok:
                    print(f"  [{tid}] shot={tried} HYG_SKIP toks={out_toks} why={hwhy} rlen={len(reasoning)}", flush=True)
                    fail_reasons[hwhy] += 1
                    continue
                ok, vmsg, dt = await asyncio.to_thread(verify_task, task, content)
                print(
                    f"  [{tid}] shot={tried} toks={out_toks} fr={fr} ok={ok} ({vmsg[:80]}) dt={dt:.2f}s",
                    flush=True,
                )
                if ok:
                    passing.append((out_toks, dt, content, reasoning, vmsg))
                else:
                    fail_reasons[vmsg.split(":")[0][:32]] += 1
                    if longest_fail is None or out_toks > longest_fail[0]:
                        longest_fail = (out_toks, content, reasoning, vmsg)
                if len(passing) >= args.m_target:
                    break
        finally:
            pending = [f for f in futs if not f.done()]
            for f in pending:
                f.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

    if not passing:
        top_err = ", ".join(f"{k}={v}" for k, v in fail_reasons.most_common(3))
        return None, None, f"FAIL ({tried} shots: {top_err})"

    passing.sort(key=lambda x: x[0])
    out_toks, dt, best_content, best_reasoning, vmsg = passing[0]
    med_tok = int(statistics.median(x[0] for x in passing))
    row = {
        "id": tid,
        "source": task.get("source", f"v3_{task['kind']}"),
        "kind": "sup",
        "mode": "think",
        "effort": args.effort,
        "license": "MIT",
        "messages": [
            {"role": "user", "content": task["prompt"]},
            {"role": "assistant", "content": best_content, "reasoning_content": best_reasoning},
        ],
        "meta": {
            "lang": task["kind"],
            "m_valid": len(passing),
            "rollouts_tried": tried,
            "completion_tokens": out_toks,
            "median_tok": med_tok,
            "valid_toks": [x[0] for x in passing],
            "runtime_s": round(dt, 3),
            "verify": vmsg,
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    }
    worst_pass = passing[-1] if (len(passing) >= 2 and passing[-1][0] > out_toks) else None
    dpo = {
        "id": tid,
        "source": row["source"],
        "effort": args.effort,
        "license": "MIT",
        "prompt": task["prompt"],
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
    }
    return row, dpo, f"KEEP m={len(passing)}/{tried} win={out_toks}t (med={med_tok}t)"


async def main_async(args: argparse.Namespace) -> None:
    out_path = Path(args.out)
    dpo_path = Path(args.dpo_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    skip_ids: set[str] = set()
    for p in (WORK / "v3_traces" / "v3_concise_traces.jsonl", out_path):
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    skip_ids.add(json.loads(ln)["id"])

    tasks = load_tasks(skip_ids)
    by_k = Counter(t["kind"] for t in tasks)
    print(
        f"[sys-burst] url={args.url} conc={args.concurrency} m_target={args.m_target} "
        f"max_rollouts={args.max_rollouts} max_tokens={args.max_tokens} todo={len(tasks)} {dict(by_k)}",
        flush=True,
    )
    if not tasks:
        return

    sem = asyncio.Semaphore(args.concurrency)
    kept = 0
    t0 = time.time()
    async with httpx.AsyncClient(timeout=httpx.Timeout(720.0, connect=30.0)) as client:
        for i, task in enumerate(tasks, 1):
            row, dpo, summary = await solve_one(task, client, sem, args)
            if row is not None:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if dpo is not None and (dpo["rejected_long_pass"] or dpo["rejected_fail"]):
                    with dpo_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(dpo, ensure_ascii=False) + "\n")
                kept += 1
            el = (time.time() - t0) / 60.0
            print(f"[sys-burst] {i}/{len(tasks)} ({el:.1f}m | kept={kept}) {task['_full_id']} [{task['kind']}]: {summary}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18092/v1")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--out", default=str(WORK / "v3_traces" / "v3_systems_extra_verified.jsonl"))
    ap.add_argument("--dpo-out", default=str(WORK / "v3_traces" / "v3_systems_extra_dpo.jsonl"))
    ap.add_argument("--effort", type=int, default=75)
    ap.add_argument("--m-target", type=int, default=6)
    ap.add_argument("--max-rollouts", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
