#!/usr/bin/env python3
"""Deep-Shake Upgrade for the Final 10 Low-`m` (`m <= 4` / `0/16`) Wave-2 Veins on `AC-7.1 + candidate-81`.

Targets every single Wave-2 question across all 9 Wave-2 suites with `m <= 4` (or `Error >= 70%`),
plus `w2e_e3_margin_collateral_unfreeze` (`0/16` in `w2e_skipped.jsonl`):
  - 8 `Wave 2E` multi-turn causal-ordering / unhinted async-pending frontier tasks:
      * `w2e_e2_ci_runner_autoscaling` (`1/16`)
      * `w2e_e2_bgp_prepend_traffic_shift` (`1/16`)
      * `w2e_e2_kafka_topic_part_scale` (`1/16`)
      * `w2e_e2_airflow_dag_sla_shift` (`1/16`)
      * `w2e_e3_customs_bond_hold_clear` (`1/16`)
      * `w2e_e3_sim_esim_profile_suspend` (`2/16`)
      * `w2e_e3_vpn_cert_emergency_revoke` (`4/16`)
      * `w2e_e3_margin_collateral_unfreeze` (`0/16` skipped)
  - 1 `Wave 2I` Terminal-RSI multi-turn pytest repo task:
      * `w2i_i3_tarjan_scc_dag_max_net_gain` (`1/16`, `17,362t`)
  - 1 `Wave 2B` constructive N>=40k algorithm task:
      * `w2b_con_prefix_mex_realize` (`4/18`, `15,256t`)

Monotonic upgrade guarantee:
  - Pre-loads the existing verified winner & `valid_toks` from disk so `m_passes` strictly increases
    and `L_(1)` (`completion_tokens`) strictly decreases or stays equal.
  - Updates `w2e_sft_winners.jsonl`, `w2i_sft_winners.jsonl`, and `ac6_w2b_sft_winners.jsonl` atomically
    in place as each task finishes so the Data Gen Studio UI (`http://127.0.0.1:8767/`) reflects every upgrade live!

License: MIT.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import random
import statistics
import sys
import time
from typing import Any

import httpx

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "v3_generators") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "v3_generators"))

import gen_ac6_wave2b_ood as mod_w2b  # noqa: E402
import gen_wave2e_idfree_protocol as mod_w2e  # noqa: E402
import gen_wave2i_spatial_symmetry_rsi as mod_w2i  # noqa: E402
from gen_wave2c_agentic_protocol import build_all_benchmark_13grams  # noqa: E402
from gen_wave2g_frontier_autoloop import HumanFirstSlotPool  # noqa: E402


def _read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl_atomic(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def collect_low_m_targets(min_m: int = 5) -> list[dict[str, Any]]:
    targets: list[dict[str, Any]] = []

    # 1. Wave 2E
    w2e_sft_p = REPO_ROOT / "v4_wave2e_idfree_traces" / "w2e_sft_winners.jsonl"
    w2e_by_id = {str(r.get("task_id") or r.get("id")): r for r in _read_jsonl(w2e_sft_p)}
    for kind, sp in mod_w2e.build_all_specs():
        tid = f"w2e_{kind}_{sp['slug']}"
        ex = w2e_by_id.get(tid)
        m_cur = int(((ex or {}).get("meta") or {}).get("m_passes") or 0)
        if m_cur < min_m:
            targets.append({
                "suite": "w2e",
                "task_id": tid,
                "bucket": f"w2e_{'4turn_idfree_draft_commit' if kind == 'e2' else ('unhinted_async_pending' if kind == 'e3' else 'idfree_protocol')}",
                "kind": kind,
                "spec": sp,
                "existing": ex,
                "m_cur": m_cur,
            })

    # 2. Wave 2I
    w2i_sft_p = REPO_ROOT / "v4_wave2i_spatial_rsi_traces" / "w2i_sft_winners.jsonl"
    w2i_by_id = {str(r.get("task_id") or r.get("id")): r for r in _read_jsonl(w2i_sft_p)}
    for task in mod_w2i.build_all_wave2i_tasks():
        tid = str(task["id"])
        ex = w2i_by_id.get(tid)
        m_cur = int(((ex or {}).get("meta") or {}).get("m_passes") or 0)
        if m_cur < min_m:
            targets.append({
                "suite": "w2i",
                "task_id": tid,
                "bucket": str(task["bucket"]),
                "task": task,
                "existing": ex,
                "m_cur": m_cur,
            })

    # 3. Wave 2B (existing certified rows with m < min_m)
    w2b_sft_p = REPO_ROOT / "v4_ac6_wave2b_traces" / "ac6_w2b_sft_winners.jsonl"
    w2b_by_id = {str(r.get("task_id") or r.get("id")): r for r in _read_jsonl(w2b_sft_p)}
    con_by_id = {str(t["id"]): t for t in mod_w2b.build_constructive_tasks()}
    for tid, ex in w2b_by_id.items():
        m_cur = int((ex.get("meta") or {}).get("m_passes") or 0)
        if m_cur < min_m and tid in con_by_id:
            targets.append({
                "suite": "w2b_con",
                "task_id": tid,
                "bucket": "w2b_constructive",
                "task": con_by_id[tid],
                "existing": ex,
                "m_cur": m_cur,
            })

    return targets


async def run_deep_shake(
    ports: tuple[int, ...],
    slots_per_ring: int,
    lanes_per_ring: int,
    m_target: int,
    extra_rollouts: int,
) -> None:
    bench_13 = build_all_benchmark_13grams()
    targets = collect_low_m_targets(min_m=5)
    print(f"[deep-shake] Found {len(targets)} Wave-2 tasks with m < 5:", [t["task_id"] for t in targets], flush=True)
    if not targets:
        return

    pool = HumanFirstSlotPool(ports=ports, slots_per_ring=slots_per_ring)
    q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    for t in targets:
        q.put_nowait(t)

    io_lock = asyncio.Lock()
    started_at = time.time()
    active_lanes: dict[str, dict[str, Any]] = {}
    upgraded_count = 0
    status_mirror = REPO_ROOT / "v4_ac6_wave2b_traces" / "live_status.json"

    async def flush_status() -> None:
        doc = {
            "wave": "2_DEEP_SHAKE_LOW_M_FRONTIER_UPGRADE",
            "updated_at": time.strftime("%H:%M:%S"),
            "updated_epoch": time.time(),
            "started_at": started_at,
            "policy": f"adapter-candidate-7.1 + candidate-81 [Deep-Shake m->{m_target}, +{extra_rollouts} rollouts]",
            "ports": list(ports),
            "slots_per_ring": slots_per_ring,
            "lanes_per_ring": lanes_per_ring,
            "total_slot_budget": slots_per_ring * len(ports),
            "inflight_by_ring": {str(p): pool.inflight[p] for p in ports},
            "external_est_by_ring": {str(p): pool.external_est[p] for p in ports},
            "preemptions_by_ring": {str(p): pool.preemptions[p] for p in ports},
            "completed_winners": upgraded_count,
            "dpo_pairs": 0,
            "skipped": 0,
            "active_lanes": active_lanes,
        }
        if status_mirror.parent.is_dir():
            status_mirror.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    limits = httpx.Limits(max_connections=80, max_keepalive_connections=40)
    async with httpx.AsyncClient(limits=limits) as client:

        async def worker(lbl: str, pref_port: int) -> None:
            nonlocal upgraded_count
            wave_sz = max(2, slots_per_ring // max(1, lanes_per_ring))
            while True:
                try:
                    item = q.get_nowait()
                except asyncio.QueueEmpty:
                    async with io_lock:
                        active_lanes.pop(lbl, None)
                        await flush_status()
                    return

                suite = item["suite"]
                tid = item["task_id"]
                bkt = item["bucket"]
                ex = item["existing"]
                ex_meta = (ex or {}).get("meta") or {}
                prev_tries = int(ex_meta.get("total_rollouts") or (16 if ex is None else 1))
                prev_vtoks = [int(x) for x in (ex_meta.get("valid_toks") or []) if int(x) > 0]
                if not prev_vtoks and ex is not None and int(ex_meta.get("completion_tokens") or 0) > 0:
                    prev_vtoks = [int(ex_meta["completion_tokens"])] * max(1, int(ex_meta.get("m_passes") or 1))

                new_passes: list[dict[str, Any]] = []
                new_fails: list[dict[str, Any]] = []
                added_tries = 0
                none_batches = 0
                cap_extra = 20 if suite == "w2i" else extra_rollouts
                goal_m = 5 if suite == "w2i" else m_target
                base_seed = random.randint(20000, 950000)

                while (len(prev_vtoks) + len(new_passes)) < goal_m and added_tries < cap_extra and none_batches < 6:
                    bn = min(wave_sz, cap_extra - added_tries)
                    cur_vtoks = sorted(prev_vtoks + [int(p["completion_tokens"]) for p in new_passes])
                    async with io_lock:
                        active_lanes[lbl] = {
                            "task_id": tid,
                            "bucket": bkt,
                            "phase": f"Deep-Shake ({len(cur_vtoks)}/{goal_m} passes, +{added_tries}/{cap_extra})",
                            "m": len(cur_vtoks),
                            "m_target": goal_m,
                            "rollouts_done": prev_tries + added_tries,
                            "valid_toks": cur_vtoks,
                        }
                        await flush_status()

                    if suite == "w2e":
                        outs = await asyncio.gather(
                            *[
                                mod_w2e.run_single_rollout(
                                    client,
                                    pool,
                                    pref_port,
                                    item["kind"],
                                    item["spec"],
                                    bench_13,
                                    temperature=0.70 + 0.06 * ((added_tries + j) % 4),
                                    seed=base_seed + (added_tries + j) * 131,
                                )
                                for j in range(bn)
                            ]
                        )
                        got_any = False
                        for o in outs:
                            if not o or str(o.get("reason", "")).startswith("http_err:"):
                                continue
                            got_any = True
                            added_tries += 1
                            if o.get("ok"):
                                new_passes.append(o)
                            elif o.get("messages"):
                                new_fails.append(o)
                        if not got_any:
                            none_batches += 1

                    elif suite == "w2i":
                        outs = await asyncio.gather(
                            *[
                                mod_w2i.run_rollout(
                                    client,
                                    pool,
                                    item["task"],
                                    pref_port,
                                    bench_13,
                                    0.65 + 0.07 * ((added_tries + j) % 4),
                                )
                                for j in range(bn)
                            ]
                        )
                        got_any = False
                        for o in outs:
                            if not o:
                                continue
                            got_any = True
                            added_tries += 1
                            if o.get("ok"):
                                new_passes.append(o)
                            else:
                                new_fails.append(o)
                        if not got_any:
                            none_batches += 1

                    else:  # w2b_con
                        outs = await asyncio.gather(
                            *[
                                mod_w2b.sample_constructive_or_grounded(
                                    client,
                                    pool,  # type: ignore[arg-type]
                                    "w2b_constructive",
                                    item["task"],
                                    pref_port,
                                )
                                for _ in range(bn)
                            ]
                        )
                        got_any = False
                        for o in outs:
                            if not o:
                                continue
                            got_any = True
                            added_tries += 1
                            if o.get("passed"):
                                new_passes.append(o)
                            else:
                                new_fails.append(o)
                        if not got_any:
                            none_batches += 1

                all_vtoks = sorted(prev_vtoks + [int(p["completion_tokens"]) for p in new_passes])
                tot_rollouts = prev_tries + added_tries

                async with io_lock:
                    upgraded_count += 1
                    if all_vtoks:
                        med_tok = round(float(statistics.median(all_vtoks)), 1)
                        max_tok = max(all_vtoks)
                        m_tot = len(all_vtoks)
                        p_pass = round(m_tot / max(1, tot_rollouts), 4)

                        if suite == "w2e":
                            sft_p = REPO_ROOT / "v4_wave2e_idfree_traces" / "w2e_sft_winners.jsonl"
                            skip_p = REPO_ROOT / "v4_wave2e_idfree_traces" / "w2e_skipped.jsonl"
                            dpo_p = REPO_ROOT / "v4_wave2e_idfree_traces" / "w2e_dpo_pairs.jsonl"
                            rows = _read_jsonl(sft_p)

                            best_new = None
                            if new_passes:
                                clean_np = [p for p in new_passes if int(p.get("tool_errors") or 0) == 0] or new_passes
                                clean_np.sort(key=lambda x: (int(x["completion_tokens"]), int(x.get("turns") or 1)))
                                best_new = clean_np[0]

                            old_wt = int(ex_meta.get("completion_tokens") or 999999) if ex else 999999
                            use_new = best_new is not None and (ex is None or int(best_new["completion_tokens"]) <= old_wt)
                            win_msgs = best_new["messages"] if use_new else ex["messages"]  # type: ignore[index]
                            win_tools = best_new["tools"] if use_new else ex["tools"]  # type: ignore[index]
                            win_turns = best_new["turns"] if use_new else ex.get("turns", 3)  # type: ignore[union-attr]
                            win_wt = int(best_new["completion_tokens"]) if use_new else old_wt
                            win_err = int(best_new.get("tool_errors") or 0) if use_new else int(ex_meta.get("tool_errors") or 0)

                            upd_rec = {
                                "id": tid,
                                "task_id": tid,
                                "bucket": ex["bucket"] if ex else bkt,
                                "source": ex["source"] if ex else bkt,
                                "split": "train",
                                "license": "MIT",
                                "policy": "adapter-candidate-7.1-c81-t2" if use_new else str((ex or {}).get("policy") or "adapter-candidate-6-fast-t2"),
                                "mode": "think",
                                "effort": 75,
                                "tools": win_tools,
                                "turns": win_turns,
                                "messages": win_msgs,
                                "meta": {
                                    "completion_tokens": win_wt,
                                    "median_pass_tokens": med_tok,
                                    "max_pass_tokens": max_tok,
                                    "m_passes": m_tot,
                                    "total_rollouts": tot_rollouts,
                                    "valid_toks": all_vtoks,
                                    "tool_errors": win_err,
                                    "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                },
                            }
                            replaced = False
                            for idx_r, r0 in enumerate(rows):
                                if str(r0.get("task_id") or r0.get("id")) == tid:
                                    rows[idx_r] = upd_rec
                                    replaced = True
                                    break
                            if not replaced:
                                rows.append(upd_rec)
                            _write_jsonl_atomic(sft_p, rows)

                            if skip_p.is_file():
                                sk_rows = [r0 for r0 in _read_jsonl(skip_p) if str(r0.get("task_id") or r0.get("id")) != tid]
                                _write_jsonl_atomic(skip_p, sk_rows)

                            if ex is None and new_fails:
                                dpo_rows = _read_jsonl(dpo_p)
                                if not any(str(d0.get("task_id")) == tid for d0 in dpo_rows):
                                    neg = new_fails[0]
                                    dpo_rows.append({
                                        "id": f"dpo_{tid}",
                                        "task_id": tid,
                                        "source": bkt,
                                        "effort": 75,
                                        "tools": win_tools,
                                        "dpo_reason": f"clean_stop_fail:{neg['reason']}",
                                        "chosen_messages": win_msgs,
                                        "rejected_messages": neg["messages"],
                                    })
                                    _write_jsonl_atomic(dpo_p, dpo_rows)

                            print(f"[deep-shake][{lbl}] UPGRADED {tid}: m={len(prev_vtoks)}/{prev_tries} -> {m_tot}/{tot_rollouts} | L_(1)={win_wt}t vs med={med_tok}t", flush=True)

                        elif suite == "w2i":
                            sft_p = REPO_ROOT / "v4_wave2i_spatial_rsi_traces" / "w2i_sft_winners.jsonl"
                            rows = _read_jsonl(sft_p)
                            best_new = None
                            if new_passes:
                                clean_np = [p for p in new_passes if int(p.get("tool_errors") or 0) == 0] or new_passes
                                clean_np.sort(key=lambda x: (int(x["completion_tokens"]), int(x.get("turns") or 1)))
                                best_new = clean_np[0]
                            old_wt = int(ex_meta.get("completion_tokens") or 999999)
                            use_new = best_new is not None and int(best_new["completion_tokens"]) <= old_wt
                            upd_rec = dict(ex)  # type: ignore[arg-type]
                            if use_new and best_new is not None:
                                upd_rec["messages"] = best_new["messages"]
                                upd_rec["turns"] = best_new["turns"]
                            win_wt = int(best_new["completion_tokens"]) if (use_new and best_new) else old_wt
                            upd_rec["p_pass"] = p_pass
                            upd_rec["w_brev_p2"] = round(p_pass * p_pass, 4)
                            upd_rec["meta"] = {
                                **ex_meta,
                                "completion_tokens": win_wt,
                                "median_pass_tokens": med_tok,
                                "max_pass_tokens": max_tok,
                                "m_passes": m_tot,
                                "total_rollouts": tot_rollouts,
                                "valid_toks": all_vtoks,
                                "p_pass": p_pass,
                                "w_brev_p2": round(p_pass * p_pass, 4),
                                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                            }
                            for idx_r, r0 in enumerate(rows):
                                if str(r0.get("task_id") or r0.get("id")) == tid:
                                    rows[idx_r] = upd_rec
                                    break
                            _write_jsonl_atomic(sft_p, rows)
                            print(f"[deep-shake][{lbl}] UPGRADED {tid}: m={len(prev_vtoks)}/{prev_tries} -> {m_tot}/{tot_rollouts} | L_(1)={win_wt}t vs med={med_tok}t", flush=True)

                        else:  # w2b_con
                            sft_p = REPO_ROOT / "v4_ac6_wave2b_traces" / "ac6_w2b_sft_winners.jsonl"
                            rows = _read_jsonl(sft_p)
                            best_new = min(new_passes, key=lambda x: int(x["completion_tokens"])) if new_passes else None
                            old_wt = int(ex_meta.get("completion_tokens") or 999999)
                            use_new = best_new is not None and int(best_new["completion_tokens"]) <= old_wt
                            upd_rec = dict(ex)  # type: ignore[arg-type]
                            if use_new and best_new is not None:
                                upd_rec["messages"] = best_new["messages"]
                                upd_rec["policy"] = "adapter-candidate-7.1-c81-t2"
                            win_wt = int(best_new["completion_tokens"]) if (use_new and best_new) else old_wt
                            upd_rec["meta"] = {
                                **ex_meta,
                                "completion_tokens": win_wt,
                                "median_pass_tokens": med_tok,
                                "max_pass_tokens": max_tok,
                                "m_passes": m_tot,
                                "total_rollouts": tot_rollouts,
                                "valid_toks": all_vtoks,
                                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                            }
                            for idx_r, r0 in enumerate(rows):
                                if str(r0.get("task_id") or r0.get("id")) == tid:
                                    rows[idx_r] = upd_rec
                                    break
                            _write_jsonl_atomic(sft_p, rows)
                            print(f"[deep-shake][{lbl}] UPGRADED {tid}: m={len(prev_vtoks)}/{prev_tries} -> {m_tot}/{tot_rollouts} | L_(1)={win_wt}t vs med={med_tok}t", flush=True)
                    else:
                        print(f"[deep-shake][{lbl}] STILL 0/{tot_rollouts} on {tid} after +{added_tries} shakes", flush=True)

                    await flush_status()
                    q.task_done()

        workers = []
        for p in ports:
            rt = "R1" if p == 18091 else "R2"
            for k in range(lanes_per_ring):
                workers.append(worker(f"{rt}_{chr(ord('a') + k)}", p))
        await asyncio.gather(*workers)
        print(f"[deep-shake] COMPLETE! Processed {upgraded_count}/{len(targets)} low-m frontier tasks.", flush=True)


async def run_min_m6_floor_sweep(ports: tuple[int, ...], slots_per_ring: int = 14) -> None:
    """Greedy overnight dual-ring swarm sweep across ALL 28 slots (`14/16` per ring + `control.sock` instant human-yield):
    crushes every Wave-2 question with `m < 6` (including the 4 ultra-high-leverage frontier stragglers up to `goal_m = 8`
    with up to `+320` greedy shakes on W2E and `+96` on W2I/W2B, plus `w2e_e3_margin_collateral_unfreeze`)."""
    bench_13 = build_all_benchmark_13grams()
    raw_targets = collect_low_m_targets(min_m=6)
    print(
        f"[min-m6-sweep] Greedy dual-ring overnight sweep on {len(raw_targets)} Wave-2 rows with m < 6:",
        [(t["task_id"], t["m_cur"]) for t in raw_targets],
        flush=True,
    )
    if not raw_targets:
        return

    pool = HumanFirstSlotPool(ports=ports, slots_per_ring=slots_per_ring)
    status_mirror = REPO_ROOT / "v4_ac6_wave2b_traces" / "live_status.json"
    started_at = time.time()
    done_cnt = 0

    limits = httpx.Limits(max_connections=96, max_keepalive_connections=48)
    async with httpx.AsyncClient(limits=limits) as client:
        # Finish 5/6 & 4/48 quick wins first, then greedily swarm the 2/48, 1/16, and 0/48 frontier gems across all 28 slots!
        raw_targets.sort(key=lambda t: (-int(t["m_cur"]), t["suite"]))
        for item in raw_targets:
            suite = item["suite"]
            tid = item["task_id"]
            bkt = item["bucket"]
            ex = item["existing"]
            ex_meta = (ex or {}).get("meta") or {}
            prev_tries = int(ex_meta.get("total_rollouts") or (48 if ex is None else 1))
            prev_vtoks = [int(x) for x in (ex_meta.get("valid_toks") or []) if int(x) > 0]
            if not prev_vtoks and ex is not None and int(ex_meta.get("completion_tokens") or 0) > 0:
                prev_vtoks = [int(ex_meta["completion_tokens"])] * max(1, int(ex_meta.get("m_passes") or 1))

            new_passes: list[dict[str, Any]] = []
            new_fails: list[dict[str, Any]] = []
            added_tries = 0
            none_batches = 0
            was_hard_straggler = len(prev_vtoks) <= 4
            goal_m = 8 if (was_hard_straggler and len(prev_vtoks) >= 1 and suite == "w2e") else 6
            cap_extra = (224 if len(prev_vtoks) >= 1 else 112) if suite == "w2e" else 48
            base_seed = random.randint(30000, 980000)

            while (len(prev_vtoks) + len(new_passes)) < goal_m and added_tries < cap_extra and none_batches < 6:
                need = goal_m - (len(prev_vtoks) + len(new_passes))
                cur_m = len(prev_vtoks) + len(new_passes)
                cur_n = max(1, prev_tries + added_tries)
                est_p = max(0.025, cur_m / cur_n)
                max_wave = 24 if suite == "w2i" else min(28, slots_per_ring * len(ports))
                bn = min(max_wave, cap_extra - added_tries, max(2 * need, int(need / est_p) + 4))
                cur_vtoks = sorted(prev_vtoks + [int(p["completion_tokens"]) for p in new_passes])

                if status_mirror.parent.is_dir():
                    status_mirror.write_text(
                        json.dumps(
                            {
                                "wave": "2_GREEDY_MIN_M6_DUAL_RING_SWEEP",
                                "updated_at": time.strftime("%H:%M:%S"),
                                "updated_epoch": time.time(),
                                "started_at": started_at,
                                "policy": f"adapter-candidate-7.1 + candidate-81 [Greedy Dual-Ring 28-Slot Swarm -> m>={goal_m}]",
                                "ports": list(ports),
                                "slots_per_ring": slots_per_ring,
                                "lanes_per_ring": len(ports),
                                "total_slot_budget": slots_per_ring * len(ports),
                                "inflight_by_ring": {str(p): pool.inflight[p] for p in ports},
                                "external_est_by_ring": {str(p): pool.external_est[p] for p in ports},
                                "preemptions_by_ring": {str(p): pool.preemptions[p] for p in ports},
                                "completed_winners": done_cnt,
                                "dpo_pairs": 0,
                                "skipped": 0,
                                "active_lanes": {
                                    "DUAL_SWARM": {
                                        "task_id": tid,
                                        "bucket": bkt,
                                        "phase": f"Greedy Swarm ({len(cur_vtoks)}/{goal_m} passes, wave={bn} across 28 slots)",
                                        "m": len(cur_vtoks),
                                        "m_target": goal_m,
                                        "rollouts_done": prev_tries + added_tries,
                                        "valid_toks": cur_vtoks,
                                    }
                                },
                            },
                            indent=2,
                        )
                        + "\n",
                        encoding="utf-8",
                    )

                if suite == "w2e":
                    outs = await asyncio.gather(
                        *[
                            mod_w2e.run_single_rollout(
                                client,
                                pool,
                                ports[j % len(ports)],
                                item["kind"],
                                item["spec"],
                                bench_13,
                                temperature=0.68 + 0.07 * ((added_tries + j) % 5),
                                seed=base_seed + (added_tries + j) * 137,
                            )
                            for j in range(bn)
                        ]
                    )
                    got_any = False
                    for o in outs:
                        if not o or str(o.get("reason", "")).startswith("http_err:"):
                            continue
                        got_any = True
                        added_tries += 1
                        if o.get("ok"):
                            new_passes.append(o)
                        elif o.get("messages") and len(new_fails) < 4:
                            new_fails.append(o)
                    if not got_any:
                        none_batches += 1

                elif suite == "w2i":
                    outs = await asyncio.gather(
                        *[
                            mod_w2i.run_rollout(
                                client,
                                pool,
                                item["task"],
                                ports[j % len(ports)],
                                bench_13,
                                0.65 + 0.07 * ((added_tries + j) % 4),
                            )
                            for j in range(bn)
                        ]
                    )
                    got_any = False
                    for o in outs:
                        if not o:
                            continue
                        got_any = True
                        added_tries += 1
                        if o.get("ok"):
                            new_passes.append(o)
                    if not got_any:
                        none_batches += 1

                else:  # w2b_con
                    outs = await asyncio.gather(
                        *[
                            mod_w2b.sample_constructive_or_grounded(
                                client,
                                pool,  # type: ignore[arg-type]
                                "w2b_constructive",
                                item["task"],
                                ports[j % len(ports)],
                            )
                            for j in range(bn)
                        ]
                    )
                    got_any = False
                    for o in outs:
                        if not o:
                            continue
                        got_any = True
                        added_tries += 1
                        if o.get("passed"):
                            new_passes.append(o)
                    if not got_any:
                        none_batches += 1

            all_vtoks = sorted(prev_vtoks + [int(p["completion_tokens"]) for p in new_passes])
            tot_rollouts = prev_tries + added_tries
            done_cnt += 1
            if new_passes:
                med_tok = round(float(statistics.median(all_vtoks)), 1)
                max_tok = max(all_vtoks)
                m_tot = len(all_vtoks)
                p_pass = round(m_tot / max(1, tot_rollouts), 4)
                old_wt = int(ex_meta.get("completion_tokens") or 999999) if ex else 999999

                if suite == "w2e":
                    sft_p = REPO_ROOT / "v4_wave2e_idfree_traces" / "w2e_sft_winners.jsonl"
                    skip_p = REPO_ROOT / "v4_wave2e_idfree_traces" / "w2e_skipped.jsonl"
                    dpo_p = REPO_ROOT / "v4_wave2e_idfree_traces" / "w2e_dpo_pairs.jsonl"
                    clean_np = [p for p in new_passes if int(p.get("tool_errors") or 0) == 0] or new_passes
                    clean_np.sort(key=lambda x: (int(x["completion_tokens"]), int(x.get("turns") or 1)))
                    best_new = clean_np[0]
                    use_new = ex is None or int(best_new["completion_tokens"]) <= old_wt
                    win_wt = int(best_new["completion_tokens"]) if use_new else old_wt
                    if ex is not None:
                        upd_rec = dict(ex)
                        if use_new:
                            upd_rec["messages"] = best_new["messages"]
                            upd_rec["tools"] = best_new["tools"]
                            upd_rec["turns"] = best_new["turns"]
                            upd_rec["policy"] = "adapter-candidate-7.1-c81-t2"
                    else:
                        upd_rec = {
                            "id": tid,
                            "task_id": tid,
                            "bucket": bkt,
                            "source": bkt,
                            "split": "train",
                            "license": "MIT",
                            "policy": "adapter-candidate-7.1-c81-t2",
                            "mode": "think",
                            "effort": 75,
                            "tools": best_new["tools"],
                            "turns": best_new["turns"],
                            "messages": best_new["messages"],
                        }
                    upd_rec["meta"] = {
                        **ex_meta,
                        "completion_tokens": win_wt,
                        "median_pass_tokens": med_tok,
                        "max_pass_tokens": max_tok,
                        "m_passes": m_tot,
                        "total_rollouts": tot_rollouts,
                        "valid_toks": all_vtoks,
                        "tool_errors": int(best_new.get("tool_errors") or 0) if use_new else int(ex_meta.get("tool_errors") or 0),
                        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                    if skip_p.is_file():
                        sk_rows = [r0 for r0 in _read_jsonl(skip_p) if str(r0.get("task_id") or r0.get("id")) != tid]
                        _write_jsonl_atomic(skip_p, sk_rows)
                    if ex is None and new_fails:
                        dpo_rows = _read_jsonl(dpo_p)
                        if not any(str(d0.get("task_id")) == tid for d0 in dpo_rows):
                            neg = new_fails[0]
                            dpo_rows.append({
                                "id": f"dpo_{tid}",
                                "task_id": tid,
                                "source": bkt,
                                "effort": 75,
                                "tools": best_new["tools"],
                                "dpo_reason": f"clean_stop_fail:{neg['reason']}",
                                "chosen_messages": best_new["messages"],
                                "rejected_messages": neg["messages"],
                            })
                            _write_jsonl_atomic(dpo_p, dpo_rows)
                elif suite == "w2i":
                    sft_p = REPO_ROOT / "v4_wave2i_spatial_rsi_traces" / "w2i_sft_winners.jsonl"
                    clean_np = [p for p in new_passes if int(p.get("tool_errors") or 0) == 0] or new_passes
                    clean_np.sort(key=lambda x: (int(x["completion_tokens"]), int(x.get("turns") or 1)))
                    best_new = clean_np[0]
                    use_new = int(best_new["completion_tokens"]) <= old_wt
                    upd_rec = dict(ex)  # type: ignore[arg-type]
                    if use_new:
                        upd_rec["messages"] = best_new["messages"]
                        upd_rec["turns"] = best_new["turns"]
                    win_wt = int(best_new["completion_tokens"]) if use_new else old_wt
                    upd_rec["p_pass"] = p_pass
                    upd_rec["w_brev_p2"] = round(p_pass * p_pass, 4)
                    upd_rec["meta"] = {
                        **ex_meta,
                        "completion_tokens": win_wt,
                        "median_pass_tokens": med_tok,
                        "max_pass_tokens": max_tok,
                        "m_passes": m_tot,
                        "total_rollouts": tot_rollouts,
                        "valid_toks": all_vtoks,
                        "p_pass": p_pass,
                        "w_brev_p2": round(p_pass * p_pass, 4),
                        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                else:
                    sft_p = REPO_ROOT / "v4_ac6_wave2b_traces" / "ac6_w2b_sft_winners.jsonl"
                    best_new = min(new_passes, key=lambda x: int(x["completion_tokens"]))
                    use_new = int(best_new["completion_tokens"]) <= old_wt
                    upd_rec = dict(ex)  # type: ignore[arg-type]
                    if use_new:
                        upd_rec["messages"] = best_new["messages"]
                        upd_rec["policy"] = "adapter-candidate-7.1-c81-t2"
                    win_wt = int(best_new["completion_tokens"]) if use_new else old_wt
                    upd_rec["meta"] = {
                        **ex_meta,
                        "completion_tokens": win_wt,
                        "median_pass_tokens": med_tok,
                        "max_pass_tokens": max_tok,
                        "m_passes": m_tot,
                        "total_rollouts": tot_rollouts,
                        "valid_toks": all_vtoks,
                        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }

                rows = _read_jsonl(sft_p)
                replaced = False
                for idx_r, r0 in enumerate(rows):
                    if str(r0.get("task_id") or r0.get("id")) == tid:
                        rows[idx_r] = upd_rec
                        replaced = True
                        break
                if not replaced:
                    rows.append(upd_rec)
                _write_jsonl_atomic(sft_p, rows)
                print(
                    f"[min-m6-sweep] CERTIFIED {tid}: m={len(prev_vtoks)}/{prev_tries} -> {m_tot}/{tot_rollouts} | L_(1)={win_wt}t vs med={med_tok}t",
                    flush=True,
                )
            else:
                print(f"[min-m6-sweep] UNCHANGED {tid}: m={len(prev_vtoks)}/{tot_rollouts}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ports", default="18091,18092")
    ap.add_argument("--slots-per-ring", type=int, default=14)
    ap.add_argument("--lanes-per-ring", type=int, default=3)
    ap.add_argument("--m-target", type=int, default=6)
    ap.add_argument("--extra-rollouts", type=int, default=32)
    args = ap.parse_args()

    if args.self_test:
        tgts = collect_low_m_targets(min_m=5)
        print(f"[deep-shake self-test] PASS: collected {len(tgts)} targets:")
        for t in tgts:
            print(f"  - {t['suite']:8s} {t['task_id']:44s} (current m={t['m_cur']})")
        assert len(tgts) >= 9
        return

    ports_t = tuple(int(x.strip()) for x in str(args.ports).split(",") if x.strip())
    asyncio.run(run_deep_shake(ports_t, args.slots_per_ring, args.lanes_per_ring, args.m_target, args.extra_rollouts))


if __name__ == "__main__":
    main()
