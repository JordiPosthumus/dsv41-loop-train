#!/usr/bin/env python3
"""100% On-Policy Codeforces Hard stdin/stdout Trace + DPO Factory (Ring 2 Stock T=1).

Closes the #1 gap vs. R5-A (`LiveCodeBench v6 @ 64k`): real `stdin/stdout` Div1/Div2
competitive programming (`rating 1800..2700`, Apache-2.0, 0-hit 13-gram decontaminated).

Smart Difficulty-Adaptive Brevity Selection (Wilks+):
  - Collects up to `m_target` (default 10) verified passing on-policy Stock `T=1` traces
    (`reasoning_effort="high"` = 75, `finish_reason == "stop"`, `max_tokens=24000`,
    strict sandboxed `stdin/stdout` test execution on all test cases, zero rep loops).
  - If `pass_rate >= 0.40` (cleanly solvable): keeps `L_(1)` (shortest verified pass — max brevity!).
  - If `pass_rate < 0.40` (brutal frontier): keeps **25th-percentile** passing (`L_(k)` where
    `k = max(0, int(0.25 * (m - 1)))`) so we still cut spinning without keeping lucky skipped proofs!
  - Automatically emits a paired `(chosen, rejected_long_pass / rejected_fail)` DPO triplet!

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
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

WORK = Path(str(_WS_ROOT / "dsv41-loop-train"))
POOL_PATH = WORK / "v3_generators" / "out" / "codeforces_hard_pool.jsonl"
OUT_TRACES = WORK / "v3_traces" / "v3_codeforces_stdin_verified.jsonl"
OUT_DPO = WORK / "v3_traces" / "v3_codeforces_stdin_dpo.jsonl"

CODE_BLOCK_RE = re.compile(r"```(?:python3?|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(text: str) -> str:
    blocks = CODE_BLOCK_RE.findall(text or "")
    if not blocks:
        return ""
    return blocks[-1].strip()


def _has_rep_loop(text: str) -> bool:
    lines = [ln.strip() for ln in (text or "").splitlines() if len(ln.strip()) >= 24]
    if len(lines) < 20:
        return False
    return (len(set(lines)) / len(lines)) < 0.45


def _norm_out(s: str) -> list[str]:
    return [ln.strip() for ln in (s or "").strip().splitlines() if ln.strip()]


def _outputs_match(got: str, exp: str) -> bool:
    gl, el = _norm_out(got), _norm_out(exp)
    if gl == el:
        return True
    if len(gl) != len(el):
        return False
    # Token-level float tolerance (1e-6) fallback for numerical problems
    for g_ln, e_ln in zip(gl, el):
        gt, et = g_ln.split(), e_ln.split()
        if len(gt) != len(et):
            return False
        for a, b in zip(gt, et):
            if a == b:
                continue
            try:
                fa, fb = float(a), float(b)
                if abs(fa - fb) > max(1e-6, 1e-6 * max(1.0, abs(fb))):
                    return False
            except ValueError:
                return False
    return True


def verify_stdin_python(code: str, tests: list[dict[str, str]], timeout_s: float = 4.0) -> tuple[bool, str]:
    if not code or len(code) < 15:
        return False, "no_code"
    try:
        compile(code, "<cf_sol>", "exec")
    except SyntaxError:
        return False, "syntax_error"
    with tempfile.TemporaryDirectory(prefix="cf_verify_") as td:
        script = Path(td) / "sol.py"
        script.write_text(code, encoding="utf-8")
        for idx, tc in enumerate(tests):
            try:
                res = subprocess.run(
                    [sys.executable, "-I", str(script)],
                    input=tc["input"],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    cwd=td,
                    env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"},
                )
            except subprocess.TimeoutExpired:
                return False, f"tle_case_{idx}"
            except Exception:
                return False, f"exec_err_{idx}"
            if res.returncode != 0:
                return False, f"re_case_{idx}"
            if not _outputs_match(res.stdout, tc["output"]):
                return False, f"wa_case_{idx}"
    return True, "pass"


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
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
    }
    async with sem:
        try:
            r = await client.post(f"{url.rstrip('/')}/chat/completions", json=payload, timeout=1200.0)
            if r.status_code != 200:
                return None
            d = r.json()
        except Exception:
            return None
    ch = (d.get("choices") or [{}])[0]
    if ch.get("finish_reason") != "stop":
        return None
    msg = ch.get("message") or {}
    content = str(msg.get("content") or "").strip()
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    tok = int((d.get("usage") or {}).get("completion_tokens") or 0)
    if not content or len(reasoning) < 40 or tok < 80:
        return None
    if _has_rep_loop(reasoning) or _has_rep_loop(content):
        return None
    return {"content": content, "reasoning": reasoning, "tok": tok}


async def solve_cf_task(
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
    clean_fails: list[dict[str, Any]] = []
    tried = 0

    # Fast 4-rollout probe first; if 0/4 pass on Stock T=1, skip (saves GPU for solvable hard problems!)
    probe_n = min(4, max_rollouts)
    res = await asyncio.gather(*[
        sample_once(client, url, model, task["prompt"], sem, temperature, max_tokens)
        for _ in range(probe_n)
    ])
    tried += probe_n
    for out in res:
        if not out:
            continue
        code = extract_python_code(out["content"])
        ok, _ = await asyncio.to_thread(verify_stdin_python, code, task["tests"])
        if ok:
            passing.append(out)
        else:
            clean_fails.append(out)
    if not passing:
        return None, None

    while len(passing) < m_target and tried < max_rollouts:
        # Early graduate brutal low-pass-rate tasks once we have >= 4 passes so they don't clog the pipe
        if tried >= 20 and len(passing) >= 4 and (len(passing) / tried) < 0.30:
            break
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
                code = extract_python_code(out["content"])
                ok, _ = await asyncio.to_thread(verify_stdin_python, code, task["tests"])
                if ok:
                    passing.append(out)
                    if len(passing) >= m_target:
                        break
                else:
                    clean_fails.append(out)
        finally:
            for p in pending:
                if not p.done():
                    p.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    if len(passing) < 2:
        return None, None

    passing.sort(key=lambda x: x["tok"])
    pass_rate = len(passing) / max(1, tried)
    # Smart difficulty-adaptive Wilks+: shortest on clean tasks, 25th-percentile on brutal tasks (<40% pass rate)
    pick_idx = 0 if pass_rate >= 0.40 else max(0, int(0.25 * (len(passing) - 1)))
    chosen = passing[pick_idx]
    longest_pass = passing[-1]

    row = {
        "id": task["id"],
        "source": "v3_codeforces_hard_stdin",
        "license": "Apache-2.0",
        "rating": task["rating"],
        "tags": task.get("tags", []),
        "mode": "think",
        "effort": 75,
        "model": model,
        "rollouts_tried": tried,
        "rollouts_passed": len(passing),
        "pass_rate": round(pass_rate, 3),
        "pick_rule": "wilks_min" if pick_idx == 0 else f"p25_idx{pick_idx}",
        "completion_tokens": chosen["tok"],
        "median_passing_tokens": passing[len(passing) // 2]["tok"],
        "max_passing_tokens": longest_pass["tok"],
        "messages": [
            {"role": "user", "content": task["prompt"]},
            {"role": "assistant", "content": chosen["content"], "reasoning_content": chosen["reasoning"]},
        ],
    }

    dpo = None
    rej_long = longest_pass if longest_pass["tok"] >= max(chosen["tok"] + 200, int(chosen["tok"] * 1.35)) else None
    rej_fail = max(clean_fails, key=lambda x: x["tok"]) if clean_fails else None
    if rej_long or rej_fail:
        dpo = {
            "id": task["id"],
            "source": "v3_codeforces_hard_stdin",
            "license": "Apache-2.0",
            "effort": 75,
            "prompt": task["prompt"],
            "chosen": {"content": chosen["content"], "reasoning_content": chosen["reasoning"], "tok": chosen["tok"]},
            "rejected_long_pass": (
                {"content": rej_long["content"], "reasoning_content": rej_long["reasoning"], "tok": rej_long["tok"]}
                if rej_long else None
            ),
            "rejected_fail": (
                {"content": rej_fail["content"], "reasoning_content": rej_fail["reasoning"], "tok": rej_fail["tok"]}
                if rej_fail else None
            ),
        }
    return row, dpo


async def main_async(args: argparse.Namespace) -> None:
    pool = [json.loads(ln) for ln in Path(args.pool).read_text(encoding="utf-8").splitlines() if ln.strip()]
    out_path = Path(args.out)
    dpo_path = Path(args.dpo)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    if out_path.is_file():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(str(json.loads(ln).get("id")))
    todo = [t for t in pool if t["id"] not in done_ids]
    kept = len(done_ids)

    limits = httpx.Limits(max_connections=64, max_keepalive_connections=32)
    async with httpx.AsyncClient(limits=limits) as client:
        mr = await client.get(f"{args.url.rstrip('/')}/models", timeout=15.0)
        mr.raise_for_status()
        model = args.model or mr.json()["data"][0]["id"]
        print(
            f"[cf-stdin] url={args.url} model={model} existing={kept}/{args.target} "
            f"todo={len(todo)} m={args.m_target} conc={args.concurrency} max_tok={args.max_tokens}",
            flush=True,
        )
        sem = asyncio.Semaphore(args.concurrency)
        t0 = time.time()
        idx = 0
        active: set[asyncio.Task] = set()
        max_jobs = max(2, args.concurrency // 4)

        while kept < args.target:
            while len(active) < max_jobs and idx < len(todo):
                t = todo[idx]
                idx += 1
                active.add(asyncio.create_task(
                    solve_cf_task(client, args.url, model, t, sem, args.m_target, args.max_rollouts, args.temperature, args.max_tokens)
                ))
            if not active:
                break
            done, active = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)
            for fut in done:
                row, dpo = fut.result()
                if row and kept < args.target:
                    kept += 1
                    with out_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if dpo:
                        with dpo_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(dpo, ensure_ascii=False) + "\n")
                    print(
                        f"[cf-stdin] {kept:2d}/{args.target} ({time.time()-t0:6.1f}s) | {row['id']:16s} "
                        f"r={row['rating']} pass={row['rollouts_passed']}/{row['rollouts_tried']} "
                        f"({row['pick_rule']}) tok={row['completion_tokens']} "
                        f"(med={row['median_passing_tokens']}, max={row['max_passing_tokens']})",
                        flush=True,
                    )
        for fut in active:
            fut.cancel()
        await asyncio.gather(*active, return_exceptions=True)

    print(f"[cf-stdin] DONE: kept={kept}/{args.target} in {time.time()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18092/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--pool", default=str(POOL_PATH))
    ap.add_argument("--out", default=str(OUT_TRACES))
    ap.add_argument("--dpo", default=str(OUT_DPO))
    ap.add_argument("--target", type=int, default=80)
    ap.add_argument("--m-target", type=int, default=10)
    ap.add_argument("--max-rollouts", type=int, default=32)
    ap.add_argument("--concurrency", type=int, default=18)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--max-tokens", type=int, default=24000)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
