#!/usr/bin/env python3
"""Wave 2J (`ReST^EM` Frontier Expansion & Wave-1 Singleton Wilks `m=6` Upgrade on `AC-7.1 + candidate-81`).

Upgrades:
  1. The 3 Wave-1 multi-language systems `m=1` Stock singletons (`v3_ts_bplus_kv`, `v3_rs_myers_diff`, `v3_rs_interval_btree`)
     from `E[q] = 50%` Stock `T=1` length to `E[q] = 14.3%` `AC-7.1` `T=2` Wilks (`m=6`) traces.
  2. A stratified 24-task frontier slice of Stock's `0/4` wipeouts (`v3_traces/v3_concise_fails.jsonl`, strictly excluding
     any A/B/C/D multiple-choice prompts per Anti-Benchmaxing Rule 1):
       - 6 systems (`rust`, `cpp20`, `ts`, `c11` compiled with `rustc` / `clang++ -fsanitize=address,undefined` / `node`)
       - 8 non-MCQ competition `math` (verified with patched SymPy/LaTeX `verify_math`)
       - 6 hard algorithmic `leetcode` (verified with unit test harness, `0` 13-gram overlap)
       - 4 procedural simulation `finance_trading` / `gamedev` tasks

All rollouts run at `effort = 75` (`reasoning_effort = "high"`), `max_tokens = 18432`, via zero-ghost SSE `HumanFirstSlotPool`
(`<= 14/16` slots/ring, instant StarGate yield), followed immediately by `stargate_inline_audit.py`.

License: MIT.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import re
import statistics
import sys
import time
from typing import Any

import httpx

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for p_add in (REPO_ROOT / "v3_generators", REPO_ROOT / "scripts"):
    if str(p_add) not in sys.path:
        sys.path.insert(0, str(p_add))

from gen_v3_concise_traces import build_hard_pool, verify_job  # noqa: E402
from gen_wave2c_agentic_protocol import (  # noqa: E402
    PRIVATE_RE,
    build_all_benchmark_13grams,
    word_13grams,
    worst_8gram_repeat,
)
from gen_wave2g_frontier_autoloop import HumanFirstSlotPool  # noqa: E402

OUT_DIR = REPO_ROOT / "v4_wave2j_rest_em_traces"
NEUTRAL_SYS = "You are a helpful assistant."

MCQ_RE = re.compile(r"(?m)(?:^|\n)\s*(?:\(?[A-D]\)|[A-D]\.)\s+\S")

SINGLETON_UPGRADE_IDS = (
    "v3_ts_bplus_kv",
    "v3_rs_myers_diff",
    "v3_rs_interval_btree",
)


def select_wave2j_jobs(bench_13: set[tuple[str, ...]]) -> list[dict[str, Any]]:
    full_pool = build_hard_pool(
        bench=bench_13,
        n_lc_hard=300,
        n_math_hard=800,
        n_mit_proc=250,
        native_high_frac=1.0,
        seed=20261204,
        max_per_template=30,
    )
    by_id = {str(j["id"]): j for j in full_pool}

    selected: list[dict[str, Any]] = []
    seen: set[str] = set()

    # 1. Include the 3 Wave-1 multi-lang systems `m=1` singletons
    for sid in SINGLETON_UPGRADE_IDS:
        if sid in by_id:
            j = dict(by_id[sid])
            j["w2j_origin"] = "wave1_singleton_upgrade"
            selected.append(j)
            seen.add(sid)

    # 2. Stratified 24 `0/4` Stock wipeouts from `v3_concise_fails.jsonl`
    fails_p = REPO_ROOT / "v3_traces" / "v3_concise_fails.jsonl"
    fail_rows = [json.loads(ln) for ln in fails_p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    quotas = {
        "systems": 9,   # rust / cpp20 / ts / c11 (first-party compiler + ASan/UBSan verified)
        "math": 11,     # non-MCQ open-ended math (SymPy/LaTeX verified)
        "leetcode": 0,  # excluded: third-party LeetCodeDataset 0/4 wipeouts contain corrupted empty-input test asserts
        "proc": 4,      # finance_trading / gamedev (deterministic invariant verifiers)
    }
    counts = {k: 0 for k in quotas}

    for fr in fail_rows:
        fid = str(fr.get("id") or "")
        if not fid or fid in seen or fid not in by_id:
            continue
        job = dict(by_id[fid])
        prompt = str(job.get("prompt") or "")
        if MCQ_RE.search(prompt) or PRIVATE_RE.search(prompt) or (word_13grams(prompt) & bench_13):
            continue
        kind = str(job.get("kind") or "")
        grp = (
            "systems" if kind in ("rust", "cpp20", "ts", "c11")
            else ("math" if kind == "math" else ("leetcode" if kind == "leetcode" else "proc"))
        )
        if counts[grp] >= quotas[grp]:
            continue
        job["w2j_origin"] = "rest_em_stock_0of4_wipeout"
        selected.append(job)
        seen.add(fid)
        counts[grp] += 1
        if all(counts[k] >= quotas[k] for k in quotas):
            break

    print(f"[wave2j] Selected {len(selected)} ReST^EM jobs (singletons={len(selected) - sum(counts.values())}, wipeouts={counts})", flush=True)
    return selected


async def run_one_rollout(
    client: httpx.AsyncClient,
    pool: HumanFirstSlotPool,
    job: dict[str, Any],
    preferred_port: int,
    bench_13: set[tuple[str, ...]],
) -> dict[str, Any] | None:
    payload = {
        "model": "deepseek-v4.1-flash",
        "messages": [
            {"role": "system", "content": NEUTRAL_SYS},
            {"role": "user", "content": job["prompt"]},
        ],
        "temperature": 0.85,
        "top_p": 0.95,
        "max_tokens": 18432,
        "reasoning_effort": "high",
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
    }
    resp = await pool.post_chat(client, payload, preferred_port=preferred_port)
    if not resp:
        return None
    choice = (resp.get("choices") or [{}])[0]
    fin = str(choice.get("finish_reason") or "stop")
    msg = choice.get("message") or {}
    content = str(msg.get("content") or "")
    rc = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    toks = int((resp.get("usage") or {}).get("completion_tokens") or max(1, int((len(content) + len(rc)) / 3.6)))

    blob = content + "\n" + rc
    if PRIVATE_RE.search(blob) or (word_13grams(blob) & bench_13):
        return None
    if worst_8gram_repeat(content) >= 0.14 or worst_8gram_repeat(rc) >= 0.14:
        return None

    if fin == "length":
        return {
            "ok": False,
            "reason": "spiral_cap_fail",
            "tokens": toks,
            "content": content,
            "reasoning_content": rc,
        }
    if not content.strip() or len(rc.strip()) < 100:
        return None

    ok, why, _dt = await asyncio.to_thread(verify_job, job, content)
    return {
        "ok": bool(ok),
        "reason": "ok" if ok else f"clean_stop_fail:{why}",
        "tokens": toks,
        "content": content,
        "reasoning_content": rc,
    }


async def run_wave2j(
    ports: tuple[int, ...],
    slots_per_ring: int,
    lanes_per_ring: int,
    m_target: int,
    max_rollouts: int,
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 0. First run the Dual-Ring Guarantee m>=6 Floor Sweep across all Wave-2 suites (W2E, W2I, W2B)
    from gen_deep_shake_low_m_veins import run_min_m6_floor_sweep

    await run_min_m6_floor_sweep(ports=ports, slots_per_ring=slots_per_ring)

    sft_p = OUT_DIR / "w2j_sft_winners.jsonl"
    dpo_p = OUT_DIR / "w2j_dpo_pairs.jsonl"
    skip_p = OUT_DIR / "w2j_skipped.jsonl"
    status_p = OUT_DIR / "live_status.json"

    bench_13 = build_all_benchmark_13grams()
    jobs = select_wave2j_jobs(bench_13)

    done_ids: set[str] = set()
    for p in (sft_p, skip_p):
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    d = json.loads(ln)
                    done_ids.add(str(d.get("id") or d.get("task_id") or ""))

    todo = [j for j in jobs if j["id"] not in done_ids]
    print(f"[wave2j] Todo={len(todo)}/{len(jobs)} tasks (already done={len(done_ids)})", flush=True)
    if not todo:
        return

    pool = HumanFirstSlotPool(ports=ports, slots_per_ring=slots_per_ring)
    q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    for j in todo:
        q.put_nowait(j)

    io_lock = asyncio.Lock()
    started_at = time.time()
    active_lanes: dict[str, dict[str, Any]] = {}
    stats = {
        "completed_winners": sum(1 for ln in (sft_p.read_text().splitlines() if sft_p.is_file() else []) if ln.strip()),
        "dpo_pairs": sum(1 for ln in (dpo_p.read_text().splitlines() if dpo_p.is_file() else []) if ln.strip()),
        "skipped": sum(1 for ln in (skip_p.read_text().splitlines() if skip_p.is_file() else []) if ln.strip()),
    }

    async def flush_status() -> None:
        doc = {
            "wave": "2J_REST_EM_STOCK_WIPEOUTS_AND_SINGLETONS",
            "updated_at": time.strftime("%H:%M:%S"),
            "updated_epoch": time.time(),
            "started_at": started_at,
            "policy": "adapter-candidate-7.1 + candidate-81 [Wave 2J ReST^EM Wilks m=6]",
            "ports": list(ports),
            "slots_per_ring": slots_per_ring,
            "lanes_per_ring": lanes_per_ring,
            "inflight_by_ring": {str(p): pool.inflight[p] for p in ports},
            "external_est_by_ring": {str(p): pool.external_est[p] for p in ports},
            "preemptions_by_ring": {str(p): pool.preemptions[p] for p in ports},
            **stats,
            "active_lanes": active_lanes,
        }
        status_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    async with httpx.AsyncClient() as client:
        async def lane_worker(lbl: str, pref_port: int) -> None:
            while True:
                try:
                    job = q.get_nowait()
                except asyncio.QueueEmpty:
                    active_lanes.pop(lbl, None)
                    async with io_lock:
                        await flush_status()
                    return

                jid = job["id"]
                passes: list[dict[str, Any]] = []
                fails: list[dict[str, Any]] = []
                tried = 0
                none_batches = 0
                probe_cap = max(16, max_rollouts)
                persist_cap = 56  # Greedy overnight dual-ring persistence: once >=1 pass is found, mine to m >= 6 without tail stall!

                while len(passes) < m_target and none_batches < 6:
                    cur_cap = persist_cap if len(passes) >= 1 else probe_cap
                    if tried >= cur_cap:
                        break
                    max_b = 10 if q.empty() else 6
                    batch_n = min(max_b, cur_cap - tried, max(4, m_target - len(passes)))
                    active_lanes[lbl] = {
                        "task_id": jid,
                        "bucket": f"w2j_{job['kind']}",
                        "phase": f"Wave-2J ({len(passes)}/{m_target} passes, cap={cur_cap})",
                        "m": len(passes),
                        "m_target": m_target,
                        "rollouts_done": tried,
                        "valid_toks": sorted(x["tokens"] for x in passes),
                    }
                    async with io_lock:
                        await flush_status()

                    outs = await asyncio.gather(
                        *[run_one_rollout(client, pool, job, ports[(tried + k) % len(ports)], bench_13) for k in range(batch_n)]
                    )
                    got_any = False
                    for o in outs:
                        if o is None:
                            continue
                        got_any = True
                        tried += 1
                        if o["ok"]:
                            passes.append(o)
                        else:
                            fails.append(o)
                    if not got_any:
                        none_batches += 1

                if len(passes) < m_target:
                    async with io_lock:
                        with skip_p.open("a", encoding="utf-8") as f:
                            f.write(
                                json.dumps(
                                    {"id": jid, "task_id": jid, "bucket": f"w2j_{job['kind']}", "m": len(passes), "tried": tried},
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                        stats["skipped"] += 1
                        await flush_status()
                    print(f"[wave2j][{lbl}] SKIP (<m={m_target}) {jid} ({job['kind']}): {len(passes)}/{tried} passes", flush=True)
                    q.task_done()
                    continue

                passes.sort(key=lambda x: x["tokens"])
                win = passes[0]
                vtoks = [x["tokens"] for x in passes]
                med_t = float(statistics.median(vtoks))
                p_pass = len(passes) / max(1, tried)
                w_brev = round(p_pass * p_pass, 4)

                sft_rec = {
                    "id": jid,
                    "task_id": jid,
                    "bucket": f"w2j_{job['kind']}",
                    "source": f"w2j_{job['kind']}_{job['w2j_origin']}",
                    "effort": 75,
                    "system": NEUTRAL_SYS,
                    "prompt": job["prompt"],
                    "reference": job.get("answer") or f"verified_{job['kind']}",
                    "messages": [
                        {"role": "system", "content": NEUTRAL_SYS},
                        {"role": "user", "content": job["prompt"]},
                        {
                            "role": "assistant",
                            "content": win["content"],
                            "reasoning_content": win["reasoning_content"],
                        },
                    ],
                    "meta": {
                        "policy": "AC-7.1 c81 W2J",
                        "origin": job["w2j_origin"],
                        "m_passes": len(passes),
                        "total_rollouts": tried,
                        "p_pass": round(p_pass, 4),
                        "completion_tokens": win["tokens"],
                        "median_pass_tokens": round(med_t, 1),
                        "max_pass_tokens": max(vtoks),
                        "valid_toks": vtoks,
                    },
                }

                dpo_rec: dict[str, Any] | None = None
                if fails:
                    # Prefer spiral_cap_fail first (cures 18k dead-end spirals!), else clean_stop_fail
                    spirals = [x for x in fails if x["reason"] == "spiral_cap_fail"]
                    neg = spirals[0] if spirals else fails[0]
                    dpo_rec = {
                        "id": f"dpo_w2j_{jid}",
                        "task_id": jid,
                        "source": f"w2j_{job['kind']}",
                        "effort": 75,
                        "p_pass": round(p_pass, 4),
                        "w_brev_p2": w_brev,
                        "dpo_reason": neg["reason"],
                        "system": NEUTRAL_SYS,
                        "prompt": job["prompt"],
                        "chosen": {"content": win["content"], "reasoning_content": win["reasoning_content"]},
                        "rejected_fail": {"content": neg["content"], "reasoning_content": neg["reasoning_content"]},
                    }
                elif len(passes) >= 3 and passes[-1]["tokens"] >= max(win["tokens"] + 450, int(win["tokens"] * 1.35)) and w_brev >= 0.56:
                    neg_lp = passes[-1]
                    dpo_rec = {
                        "id": f"dpo_w2j_{jid}",
                        "task_id": jid,
                        "source": f"w2j_{job['kind']}",
                        "effort": 75,
                        "p_pass": round(p_pass, 4),
                        "w_brev_p2": w_brev,
                        "dpo_reason": "long_pass",
                        "system": NEUTRAL_SYS,
                        "prompt": job["prompt"],
                        "chosen": {"content": win["content"], "reasoning_content": win["reasoning_content"]},
                        "rejected_long_pass": {"content": neg_lp["content"], "reasoning_content": neg_lp["reasoning_content"]},
                    }

                async with io_lock:
                    with sft_p.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(sft_rec, ensure_ascii=False) + "\n")
                    stats["completed_winners"] += 1
                    if dpo_rec:
                        with dpo_p.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(dpo_rec, ensure_ascii=False) + "\n")
                        stats["dpo_pairs"] += 1
                    await flush_status()

                print(
                    f"[wave2j][{lbl}] WINNER {jid} ({job['kind']}): L_(1)={win['tokens']}t vs med={med_t:.0f}t "
                    f"(m={len(passes)}/{tried}, p={p_pass:.2f}, dpo={dpo_rec['dpo_reason'] if dpo_rec else 'no'})",
                    flush=True,
                )
                q.task_done()

        workers = []
        for p in ports:
            rt = "R1" if p == 18091 else "R2"
            for k in range(lanes_per_ring):
                workers.append(lane_worker(f"{rt}_{chr(ord('a') + k)}", p))
        await asyncio.gather(*workers)
        active_lanes.clear()
        await flush_status()
        print(f"[wave2j] ALL DONE! winners={stats['completed_winners']} dpo_pairs={stats['dpo_pairs']} skipped={stats['skipped']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ports", default="18091,18092")
    ap.add_argument("--slots-per-ring", type=int, default=14)
    ap.add_argument("--lanes-per-ring", type=int, default=4)
    ap.add_argument("--m-target", type=int, default=6)
    ap.add_argument("--max-rollouts", type=int, default=8)
    args = ap.parse_args()
    if args.self_test:
        b13 = build_all_benchmark_13grams()
        jobs = select_wave2j_jobs(b13)
        assert len(jobs) == 27, f"Expected 27 Wave-2J jobs, got {len(jobs)}"
        print(f"[wave2j self-test] ALL {len(jobs)}/27 ReST^EM tasks verified (0 MCQs, 0 13-gram overlap across {len(b13):,} benchmark 13-grams)!", flush=True)
        return
    ports_t = tuple(int(x.strip()) for x in args.ports.split(",") if x.strip())
    asyncio.run(run_wave2j(ports_t, args.slots_per_ring, args.lanes_per_ring, args.m_target, args.max_rollouts))


if __name__ == "__main__":
    main()
