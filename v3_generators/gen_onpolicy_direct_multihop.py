#!/usr/bin/env python3
"""100% On-Policy Concise Direct Multi-Hop Generator (Wilks shortest-of-m in Direct mode).

Replaces the off-policy synthetic `v3_silent_multihop` rows with genuinely on-policy
`DeepSeek-V4.1-Flash` Direct (`thinking=False`) trajectories across 4 deterministic
multi-hop state-tracking families:
  1. var_track     (register mutation chain)
  2. pointer_chase (conditional graph pointer-chasing)
  3. mod_dag       (layered modular arithmetic DAG)
  4. fsm_trace     (deterministic finite-state machine trace)

For every prompt:
  - Queries Stock DeepSeek-V4.1-Flash in authentic Direct mode (`thinking=False`).
  - Enforces strict completeness (`finish_reason == "stop"`, zero `<think>` leakage).
  - Verifies 100% exact ground-truth match on the final line.
  - Collects up to `m_target` (default 8) passing rollouts and keeps the SHORTEST
    passing on-policy trace (Wilks brevity order-statistic), plus emits a paired
    shortest-vs-longest DPO brevity pair when length spread >= 1.25x.

License: MIT (100% original procedural Python).
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import argparse
import asyncio
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_silent_multihop as GSM  # noqa: E402

WORK = Path(str(_WS_ROOT / "dsv41-loop-train"))
DEFAULT_OUT = WORK / "v3_traces" / "v3_onpolicy_direct_multihop.jsonl"
DEFAULT_DPO = WORK / "v3_traces" / "v3_onpolicy_direct_multihop_dpo.jsonl"

OLD_TAIL_RE = re.compile(
    r"Output ONLY (the final (?:values|state)[^\n]*|the integer value of OUT) with no explanation\.$"
)


def make_concise_prompt(task: dict[str, Any]) -> str:
    """Turn the off-policy zero-explanation tail into a natural concise Direct instruction."""
    p = task["prompt"].strip()
    fam = task["family"]
    if fam == "var_track":
        m = re.search(r"final values of (\w+) and (\w+)", p)
        v1, v2 = (m.group(1), m.group(2)) if m else ("a", "b")
        tail = (
            f"Solve concisely with brief compact steps (no fluff) and end on the final line with ONLY:\n"
            f"`{v1}=<int>, {v2}=<int>`"
        )
    elif fam == "pointer_chase":
        tail = (
            "Solve concisely with brief compact steps (no fluff) and end on the final line with ONLY:\n"
            "`node=<NAME>, acc=<int>`"
        )
    elif fam == "mod_dag":
        tail = (
            "Solve concisely with brief compact steps (no fluff) and end on the final line with ONLY:\n"
            "`<int>`"
        )
    else:
        tail = (
            "Solve concisely with brief compact steps (no fluff) and end on the final line with ONLY:\n"
            "`state=<STATE>, score=<int>, combo=<int>`"
        )
    if OLD_TAIL_RE.search(p):
        return OLD_TAIL_RE.sub(tail, p)
    return p + "\n\n" + tail


def verify_direct_answer(task: dict[str, Any], content: str) -> tuple[bool, str]:
    """Strict exact match on the final non-empty line (strips surrounding backticks/markdown/boxed)."""
    exp = " ".join(str(task["answer"]).strip().split())
    lines = [ln.strip() for ln in (content or "").splitlines() if ln.strip()]
    if not lines:
        return False, "empty"
    last = lines[-1]
    # Strip optional markdown bold / backticks / \boxed{...} / `OUT = ` prefix for mod_dag
    last = re.sub(r"^\*\*|\*\*$", "", last).strip()
    last = last.strip("`").strip()
    m_box = re.fullmatch(r"\\boxed\{(.+)\}", last)
    if m_box:
        last = m_box.group(1).strip().strip("`")
    last = re.sub(r"<([^<>]+)>", r"\1", last)
    if task["family"] == "mod_dag":
        m_out = re.fullmatch(r"(?:OUT\s*=\s*)?(-?\d+)", last)
        if m_out:
            last = m_out.group(1)
    norm = " ".join(last.split())
    if norm == exp:
        return True, "exact_final_line"
    return False, f"expected={exp!r} got={norm[:100]!r}"


def build_candidate_pool(per_family: int = 24, seed: int = 20261204) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    gens = [
        ("var_track", lambda r, i: GSM.gen_var_track(r, i, hops=r.randint(4, 7))),
        ("pointer_chase", lambda r, i: GSM.gen_pointer_chase(r, i, hops=r.randint(4, 7))),
        ("mod_dag", lambda r, i: GSM.gen_mod_dag(r, i, layers=r.randint(3, 4))),
        ("fsm_trace", lambda r, i: GSM.gen_fsm_trace(r, i, hops=r.randint(5, 7))),
    ]
    pool: list[dict[str, Any]] = []
    idx = 0
    for k in range(per_family):
        for fam, fn in gens:
            t = fn(rng, idx)
            t["id"] = f"v3_odmh_{fam}_{idx:04d}"
            t["prompt"] = make_concise_prompt(t)
            pool.append(t)
            idx += 1
    return pool


async def sample_once(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    prompt: str,
    sem: asyncio.Semaphore,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any] | None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "top_p": 0.95,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"thinking": False},
    }
    async with sem:
        try:
            r = await client.post(f"{url.rstrip('/')}/chat/completions", json=payload, timeout=180.0)
            if r.status_code != 200:
                return None
            d = r.json()
            ch = (d.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            content = str(msg.get("content") or "").strip()
            rc = str(msg.get("reasoning_content") or "").strip()
            finish = ch.get("finish_reason")
            usage = d.get("usage") or {}
            ctok = int(usage.get("completion_tokens") or max(1, len(content) // 4))
            return {
                "content": content,
                "reasoning": rc,
                "finish_reason": finish,
                "completion_tokens": ctok,
            }
        except Exception:
            return None


async def solve_task(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    task: dict[str, Any],
    sem: asyncio.Semaphore,
    m_target: int,
    max_rollouts: int,
    temperature: float,
    max_tokens: int,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    passing: list[dict[str, Any]] = []
    tried = 0
    # Probe 4 first; if 0/4 pass, skip (too hard for Stock Direct -> avoids off-distribution stretch)
    probe_n = min(4, max_rollouts)
    res = await asyncio.gather(*[
        sample_once(client, url, model, task["prompt"], sem, temperature, max_tokens)
        for _ in range(probe_n)
    ])
    tried += probe_n
    for out in res:
        if not out:
            continue
        if out["finish_reason"] != "stop":
            continue
        if out["reasoning"] or "<think>" in out["content"] or "</think>" in out["content"]:
            continue
        ok, _ = verify_direct_answer(task, out["content"])
        if ok:
            passing.append(out)
    if not passing:
        return None, None

    # Fill remaining passing rollouts up to m_target with immediate straggler cancel
    while len(passing) < m_target and tried < max_rollouts:
        need = m_target - len(passing)
        batch_n = min(max_rollouts - tried, max(need + 2, 4))
        pending = [
            asyncio.create_task(sample_once(client, url, model, task["prompt"], sem, temperature, max_tokens))
            for _ in range(batch_n)
        ]
        try:
            for fut in asyncio.as_completed(pending):
                out = await fut
                tried += 1
                if not out:
                    continue
                if out["finish_reason"] != "stop":
                    continue
                if out["reasoning"] or "<think>" in out["content"] or "</think>" in out["content"]:
                    continue
                ok, _ = verify_direct_answer(task, out["content"])
                if ok:
                    passing.append(out)
                    if len(passing) >= m_target:
                        break
        finally:
            for p in pending:
                if not p.done():
                    p.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    if len(passing) < 2:
        return None, None

    passing.sort(key=lambda x: x["completion_tokens"])
    best = passing[0]
    worst = passing[-1]
    row = {
        "id": task["id"],
        "source": "v3_onpolicy_direct_multihop",
        "family": task["family"],
        "mode": "direct",
        "effort": None,
        "license": "MIT",
        "model": model,
        "rollouts_tried": tried,
        "rollouts_passed": len(passing),
        "completion_tokens": best["completion_tokens"],
        "median_passing_tokens": passing[len(passing) // 2]["completion_tokens"],
        "max_passing_tokens": worst["completion_tokens"],
        "messages": [
            {"role": "user", "content": task["prompt"]},
            {"role": "assistant", "content": best["content"]},
        ],
        "meta": {**task.get("meta", {}), "family": task["family"], "hops": task["hops"]},
    }
    dpo = None
    if worst["completion_tokens"] >= max(best["completion_tokens"] + 32, int(best["completion_tokens"] * 1.25)):
        dpo = {
            "id": task["id"],
            "source": "v3_onpolicy_direct_multihop",
            "mode": "direct",
            "license": "MIT",
            "prompt": task["prompt"],
            "chosen": best["content"],
            "rejected": worst["content"],
            "chosen_tokens": best["completion_tokens"],
            "rejected_tokens": worst["completion_tokens"],
        }
    return row, dpo


async def main_async(args: argparse.Namespace) -> None:
    out_path = Path(args.out)
    dpo_path = Path(args.dpo)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    limits = httpx.Limits(max_connections=64, max_keepalive_connections=32)
    async with httpx.AsyncClient(limits=limits) as client:
        mr = await client.get(f"{args.url.rstrip('/')}/models", timeout=15.0)
        mr.raise_for_status()
        model = args.model or mr.json()["data"][0]["id"]
        print(f"[odmh] Connected to {args.url} | model={model} | target={args.target_per_family}/family (total {args.target_per_family * 4}) | m={args.m_target} conc={args.concurrency}", flush=True)

        pool = build_candidate_pool(per_family=args.target_per_family * 3, seed=args.seed)
        sem = asyncio.Semaphore(args.concurrency)
        kept_by_fam: Counter[str] = Counter()
        kept_rows: list[dict[str, Any]] = []
        dpo_rows: list[dict[str, Any]] = []
        t0 = time.time()

        # Process 4 concurrent tasks at a time (1 per family) so all 18 slots stay busy!
        idx = 0
        active: set[asyncio.Task] = set()
        target_total = args.target_per_family * 4

        def next_eligible() -> dict[str, Any] | None:
            nonlocal idx
            while idx < len(pool):
                t = pool[idx]
                idx += 1
                if kept_by_fam[t["family"]] < args.target_per_family:
                    return t
            return None

        while len(kept_rows) < target_total:
            while len(active) < 4:
                t = next_eligible()
                if t is None:
                    break
                active.add(asyncio.create_task(
                    solve_task(client, args.url, model, t, sem, args.m_target, args.max_rollouts, args.temperature, args.max_tokens)
                ))
            if not active:
                break
            done, active = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)
            for fut in done:
                row, dpo = fut.result()
                if row and kept_by_fam[row["family"]] < args.target_per_family:
                    kept_by_fam[row["family"]] += 1
                    kept_rows.append(row)
                    with out_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if dpo:
                        dpo_rows.append(dpo)
                        with dpo_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(dpo, ensure_ascii=False) + "\n")
                    el = time.time() - t0
                    print(
                        f"[odmh] {len(kept_rows):2d}/{target_total} ({el:5.1f}s) | {row['id']:26s} "
                        f"pass={row['rollouts_passed']}/{row['rollouts_tried']} "
                        f"tok={row['completion_tokens']} (med={row['median_passing_tokens']}, max={row['max_passing_tokens']}) "
                        f"| fam={dict(kept_by_fam)}",
                        flush=True,
                    )
        for fut in active:
            fut.cancel()
        await asyncio.gather(*active, return_exceptions=True)

    toks = sorted(r["completion_tokens"] for r in kept_rows)
    meds = sorted(r["median_passing_tokens"] for r in kept_rows)
    print(
        f"\n[odmh] DONE: kept={len(kept_rows)} ({dict(kept_by_fam)}) dpo={len(dpo_rows)} in {time.time()-t0:.1f}s | "
        f"kept tok min/med/max={toks[0]}/{toks[len(toks)//2]}/{toks[-1]} vs raw median={meds[len(meds)//2]}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18091/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--dpo", default=str(DEFAULT_DPO))
    ap.add_argument("--target-per-family", type=int, default=12)
    ap.add_argument("--m-target", type=int, default=8)
    ap.add_argument("--max-rollouts", type=int, default=16)
    ap.add_argument("--concurrency", type=int, default=18)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()
    # Fresh file on clean run
    for p in (Path(args.out), Path(args.dpo)):
        if p.exists():
            p.unlink()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
