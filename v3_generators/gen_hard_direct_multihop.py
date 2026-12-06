#!/usr/bin/env python3
"""100% On-Policy Frontier-Hard Direct Multi-Hop Generator (thinking=False, 12.5%-75% pass band).

Complements our 48 clean baseline Direct traces (`v3_onpolicy_direct_multihop.jsonl`) with
genuinely frontier-hard Direct (`thinking=False`) multi-hop state-tracking problems where
Stock DeepSeek-V4.1-Flash makes real arithmetic / state-carry errors on T=1 (passing only
15%..75% of rollouts), giving T=2/T=3 recurrent depth real Direct-mode error-recovery signal.

Strict Quality Gates:
  1. 100% pure on-policy Stock T=1 Direct (`chat_template_kwargs={"thinking": False}`).
  2. Strict completeness: `finish_reason == "stop"`, ZERO `<think>`/`</think>` or `reasoning_content`.
  3. Frontier difficulty band: probe 8 rollouts; drop if 0/8 (too hard) OR >75% (too easy —
     avoids wasting budget on trivial 8/8 items).
  4. Wilks shortest-of-m (`m_target=6`, `max_rollouts=16`) among passing rollouts; prefers
     zero-preamble compact 1-line-per-step traces and saves full `valid_toks` for histogram UI.
  5. Emits high-signal Direct DPO pairs: (a) accuracy pair (shortest pass vs wrong-answer rollout)
     AND (b) brevity pair when passing length spread >= 1.25x.
  6. Resumable (skips already-completed IDs) + writes `hard_direct_live_status.json` for UI.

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
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_silent_multihop as GSM  # noqa: E402
from gen_onpolicy_direct_multihop import OLD_TAIL_RE, verify_direct_answer  # noqa: E402

WORK = Path(str(_WS_ROOT / "dsv41-loop-train"))
TRACE_DIR = WORK / "v3_traces"
DEFAULT_OUT = TRACE_DIR / "v3_hard_direct_multihop.jsonl"
DEFAULT_DPO = TRACE_DIR / "v3_hard_direct_multihop_dpo.jsonl"
LIVE_STATUS = TRACE_DIR / "hard_direct_live_status.json"


def make_tight_direct_prompt(task: dict[str, Any]) -> str:
    """Ask Stock for compact 1-line-per-step execution with no preamble or fluff."""
    p = task["prompt"].strip()
    fam = task["family"]
    if fam == "var_track":
        m = re.search(r"final values of (\w+) and (\w+)", p)
        v1, v2 = (m.group(1), m.group(2)) if m else ("a", "b")
        fmt = f"`{v1}=<int>, {v2}=<int>`"
    elif fam == "pointer_chase":
        fmt = "`node=<NAME>, acc=<int>`"
    elif fam == "mod_dag":
        fmt = "`<int>`"
    else:
        fmt = "`state=<STATE>, score=<int>, combo=<int>`"

    tail = (
        f"Solve with compact 1-line-per-step state updates (no intro or fluff), "
        f"and end on the final line with ONLY:\n{fmt}"
    )
    if OLD_TAIL_RE.search(p):
        return OLD_TAIL_RE.sub(tail, p)
    return p + "\n\n" + tail


def build_hard_pool(per_family: int = 36, seed: int = 20261205) -> list[dict[str, Any]]:
    """Build harder 10-15 hop / 5-6 layer Direct multi-hop candidates with disjoint seed."""
    rng = random.Random(seed)
    gens = [
        ("var_track", lambda r, i: GSM.gen_var_track(r, i, hops=r.randint(10, 14))),
        ("pointer_chase", lambda r, i: GSM.gen_pointer_chase(r, i, hops=r.randint(11, 15))),
        ("mod_dag", lambda r, i: GSM.gen_mod_dag(r, i, layers=r.randint(5, 6))),
        ("fsm_trace", lambda r, i: GSM.gen_fsm_trace(r, i, hops=r.randint(11, 15))),
    ]
    pool: list[dict[str, Any]] = []
    idx = 0
    for _ in range(per_family):
        for fam, fn in gens:
            t = fn(rng, idx)
            t["id"] = f"v3_hdmh_{fam}_{idx:04d}"
            t["prompt"] = make_tight_direct_prompt(t)
            pool.append(t)
            idx += 1
    return pool


def self_test() -> None:
    pool = build_hard_pool(per_family=4, seed=20261205)
    assert len(pool) == 16
    for t in pool:
        ok, reason = verify_direct_answer(t, f"step 1: ...\n\n{t['answer']}")
        assert ok, f"Verifier failed on gold answer for {t['id']}: {reason}"
        bad_ok, _ = verify_direct_answer(t, "step 1: ...\n\nWRONG_99999")
        assert not bad_ok, f"Verifier accepted wrong answer for {t['id']}"
        assert "Output ONLY" not in t["prompt"], f"Old off-policy tail leaked in {t['id']}"
    fams = Counter(t["family"] for t in pool)
    hops = {f: [t["hops"] for t in pool if t["family"] == f] for f in fams}
    print(f"[hard-direct] SELF-TEST PASS: {len(pool)} tasks verified | hops={hops}", flush=True)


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
            content = str(msg.get("content") or "").replace("\r\n", "\n").replace("\r", "\n").strip()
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


def _clean_valid(out: dict[str, Any] | None) -> bool:
    if not out or out["finish_reason"] != "stop":
        return False
    if out["reasoning"] or "<think>" in out["content"] or "</think>" in out["content"]:
        return False
    if out["completion_tokens"] < 35:
        return False
    return True


def _write_live(in_flight: dict[str, Any]) -> None:
    try:
        LIVE_STATUS.write_text(
            json.dumps({"updated_at": time.time(), "in_flight": in_flight}, indent=1),
            encoding="utf-8",
        )
    except Exception:
        pass


async def solve_hard_task(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    task: dict[str, Any],
    sem: asyncio.Semaphore,
    in_flight: dict[str, Any],
    m_target: int,
    max_rollouts: int,
    temperature: float,
    max_tokens: int,
    max_probe_pass_rate: float,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], str]:
    tid = task["id"]
    key = f"[R2] {tid}"
    in_flight[key] = {
        "kind": "hard_direct",
        "effort": "Dir",
        "phase": f"probe 0/8 ({task['family']} h={task['hops']})",
        "m": 0,
        "m_target": m_target,
        "rollouts": 0,
        "valid_toks": [],
    }
    _write_live(in_flight)

    passing: list[dict[str, Any]] = []
    failing: list[dict[str, Any]] = []
    tried = 0

    try:
        # Phase 1: 8-rollout difficulty probe to isolate true frontier (1..6 / 8 passing)
        probe_n = min(8, max_rollouts)
        res = await asyncio.gather(*[
            sample_once(client, url, model, task["prompt"], sem, temperature, max_tokens)
            for _ in range(probe_n)
        ])
        tried += probe_n
        for out in res:
            if not _clean_valid(out):
                continue
            ok, _ = verify_direct_answer(task, out["content"])
            if ok:
                passing.append(out)
            else:
                failing.append(out)

        probe_rate = len(passing) / max(1, probe_n)
        if len(passing) == 0:
            return None, [], f"too_hard(0/{probe_n})"
        if probe_rate > max_probe_pass_rate:
            return None, [], f"too_easy({len(passing)}/{probe_n})"

        in_flight[key]["phase"] = f"sampling {len(passing)}/{m_target} (probe {len(passing)}/{probe_n})"
        in_flight[key]["m"] = len(passing)
        in_flight[key]["rollouts"] = tried
        in_flight[key]["valid_toks"] = sorted(x["completion_tokens"] for x in passing)
        _write_live(in_flight)

        # Phase 2: fill up to m_target passing rollouts (up to max_rollouts)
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
                    if not _clean_valid(out):
                        continue
                    ok, _ = verify_direct_answer(task, out["content"])
                    if ok:
                        passing.append(out)
                        in_flight[key]["m"] = len(passing)
                        in_flight[key]["rollouts"] = tried
                        in_flight[key]["valid_toks"] = sorted(x["completion_tokens"] for x in passing)
                        _write_live(in_flight)
                        if len(passing) >= m_target:
                            break
                    else:
                        failing.append(out)
            finally:
                for p in pending:
                    if not p.done():
                        p.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

        if len(passing) < 2:
            return None, [], f"low_m({len(passing)}/{tried})"

        passing.sort(key=lambda x: x["completion_tokens"])
        best = passing[0]
        worst_pass = passing[-1]
        vtoks = [x["completion_tokens"] for x in passing]
        med_tok = int(statistics.median(vtoks))
        pass_rate = len(passing) / max(1, tried)

        row = {
            "id": tid,
            "source": "v3_hard_direct_multihop",
            "family": task["family"],
            "mode": "direct",
            "effort": None,
            "license": "MIT",
            "model": model,
            "rollouts_tried": tried,
            "rollouts_passed": len(passing),
            "pass_rate": round(pass_rate, 4),
            "completion_tokens": best["completion_tokens"],
            "median_passing_tokens": med_tok,
            "max_passing_tokens": worst_pass["completion_tokens"],
            "valid_toks": vtoks,
            "messages": [
                {"role": "user", "content": task["prompt"]},
                {"role": "assistant", "content": best["content"]},
            ],
            "meta": {**task.get("meta", {}), "family": task["family"], "hops": task["hops"], "frontier_band": True},
        }

        dpos: list[dict[str, Any]] = []
        # 1) High-signal Accuracy DPO pair: shortest verified pass vs plausible wrong rollout
        if failing:
            failing.sort(key=lambda x: abs(x["completion_tokens"] - best["completion_tokens"]))
            rej = failing[0]
            dpos.append({
                "id": f"{tid}_acc",
                "source": "v3_hard_direct_multihop",
                "dpo_kind": "accuracy",
                "mode": "direct",
                "license": "MIT",
                "prompt": task["prompt"],
                "chosen": best["content"],
                "rejected": rej["content"],
                "chosen_tokens": best["completion_tokens"],
                "rejected_tokens": rej["completion_tokens"],
            })
        # 2) Brevity DPO pair if >= 1.25x spread among passing rollouts
        if worst_pass["completion_tokens"] >= max(best["completion_tokens"] + 32, int(best["completion_tokens"] * 1.25)):
            dpos.append({
                "id": f"{tid}_brev",
                "source": "v3_hard_direct_multihop",
                "dpo_kind": "brevity",
                "mode": "direct",
                "license": "MIT",
                "prompt": task["prompt"],
                "chosen": best["content"],
                "rejected": worst_pass["content"],
                "chosen_tokens": best["completion_tokens"],
                "rejected_tokens": worst_pass["completion_tokens"],
            })
        return row, dpos, "ok"
    finally:
        in_flight.pop(key, None)
        _write_live(in_flight)


async def main_async(args: argparse.Namespace) -> None:
    out_path = Path(args.out)
    dpo_path = Path(args.dpo)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    kept_by_fam: Counter[str] = Counter()
    kept_rows: list[dict[str, Any]] = []
    if out_path.is_file():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            done_ids.add(r["id"])
            kept_by_fam[r.get("family", "?")] += 1
            kept_rows.append(r)

    target_total = args.target_per_family * 4
    if len(kept_rows) >= target_total:
        print(f"[hard-direct] Already have {len(kept_rows)}/{target_total} rows -> done.", flush=True)
        return

    limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)
    async with httpx.AsyncClient(limits=limits) as client:
        mr = await client.get(f"{args.url.rstrip('/')}/models", timeout=15.0)
        mr.raise_for_status()
        model = args.model or mr.json()["data"][0]["id"]
        print(
            f"[hard-direct] url={args.url} model={model} existing={len(kept_rows)}/{target_total} "
            f"({dict(kept_by_fam)}) m={args.m_target} max_r={args.max_rollouts} conc={args.concurrency} "
            f"band=<= {int(args.max_probe_pass_rate * 100)}%",
            flush=True,
        )

        pool = [t for t in build_hard_pool(per_family=args.target_per_family * 6, seed=args.seed) if t["id"] not in done_ids]
        sem = asyncio.Semaphore(args.concurrency)
        in_flight: dict[str, Any] = {}
        skips: Counter[str] = Counter()
        dpo_n = 0
        t0 = time.time()

        idx = 0
        active: set[asyncio.Task] = set()

        def next_eligible() -> dict[str, Any] | None:
            nonlocal idx
            while idx < len(pool):
                t = pool[idx]
                idx += 1
                if kept_by_fam[t["family"]] < args.target_per_family:
                    return t
            return None

        while len(kept_rows) < target_total:
            while len(active) < 2:
                t = next_eligible()
                if t is None:
                    break
                active.add(asyncio.create_task(
                    solve_hard_task(
                        client, args.url, model, t, sem, in_flight,
                        args.m_target, args.max_rollouts, args.temperature,
                        args.max_tokens, args.max_probe_pass_rate,
                    )
                ))
            if not active:
                break
            done, active = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)
            for fut in done:
                row, dpos, status = fut.result()
                if row and kept_by_fam[row["family"]] < args.target_per_family:
                    kept_by_fam[row["family"]] += 1
                    kept_rows.append(row)
                    with out_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    for d in dpos:
                        dpo_n += 1
                        with dpo_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(d, ensure_ascii=False) + "\n")
                    el = time.time() - t0
                    print(
                        f"[hard-direct] {len(kept_rows):2d}/{target_total} ({el:5.1f}s) | {row['id']:26s} "
                        f"pass={row['rollouts_passed']}/{row['rollouts_tried']} ({int(row['pass_rate']*100):2d}%) "
                        f"tok={row['completion_tokens']} (med={row['median_passing_tokens']}, max={row['max_passing_tokens']}) "
                        f"dpo=+{len(dpos)} | fam={dict(kept_by_fam)}",
                        flush=True,
                    )
                else:
                    skips[status.split("(")[0]] += 1
        for fut in active:
            fut.cancel()
        await asyncio.gather(*active, return_exceptions=True)

    _write_live({})
    print(
        f"[hard-direct] DONE: kept={len(kept_rows)} ({dict(kept_by_fam)}) dpo={dpo_n} skips={dict(skips)} in {time.time()-t0:.1f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:18092/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--dpo", default=str(DEFAULT_DPO))
    ap.add_argument("--target-per-family", type=int, default=8)
    ap.add_argument("--m-target", type=int, default=6)
    ap.add_argument("--max-rollouts", type=int, default=16)
    ap.add_argument("--max-probe-pass-rate", type=float, default=0.75)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
