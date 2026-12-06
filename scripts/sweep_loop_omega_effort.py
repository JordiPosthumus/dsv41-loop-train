#!/usr/bin/env python3
"""Two-Stage Grid Search over (Loop Depth T, LoopCD-Hidden Omega, Effort, Temperature) for v2_super_coda2.

Designed to run AFTER `v2_super_coda2` finishes Step 600 (zero GPU contention during training!).

Stage 1 (`--stage offline`, M3 Ultra, teacher-forced, ~10 min):
  Sweeps `(T in {2, 3, 4}) x (omega in {0.0, 0.15, 0.25, 0.30, 0.40}) x (ref in {prev, first})`
  via Jason Titus's `mlx-stq-trainer/tools/loop_eval.py` against cached entries + held-out rows
  to find the exact best `(T, omega, ref)` on NLL + early-</think> stop safety with zero generation cost.

Stage 2 (`--stage live`, Ring Two OpenAI endpoint):
  Evaluates `(effort in {25, 50, 75}) x (temperature in {0.0, 0.6, 1.0})` on a clean, 100% MIT
  12-problem deterministic calibration slice from `v3_generators/out/v3_all_code_prompts.jsonl`
  (zero benchmark contamination!), reporting:
    - exact pass rate (verified deterministically in isolated Python subprocesses),
    - median & p90 completion tokens,
    - median think-to-answer character ratio,
    - tokens per solved problem (`total_out_toks / solved`),
    - projected net points/hour ("Hourglass velocity")!

Stage 3 (`--stage summary`):
  Prints a unified ranked leaderboard table across ALL saved `grid_search/live_grid_*.json` runs
  so you can directly compare `(T, omega, effort, temp)` side-by-side!

License: MIT.
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import argparse
import asyncio
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

WORK = Path(str(_WS_ROOT / "dsv41-loop-train"))
TRAINER = Path(str(_WS_ROOT / "mlx-stq-trainer"))
V3_DIR = WORK / "v3_generators"


def p90(vals: list[int | float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, math.ceil(0.90 * len(s)) - 1)
    return float(s[idx])


def run_offline_omega_sweep(args: argparse.Namespace) -> None:
    ckpt = Path(args.ckpt).resolve()
    if not ckpt.is_dir():
        raise SystemExit(f"Checkpoint not found: {ckpt}")

    val_items = WORK / "runs/v2_super_coda2/omega_sweep_val48_items.jsonl"
    if not val_items.is_file():
        rows_path = WORK / "loopdata_v2/rows.clean.jsonl"
        all_rows = [json.loads(ln) for ln in rows_path.read_text().splitlines() if ln.strip()]
        # Exact held-out 48 supervised validation rows (matches loop_sft_train.py: val = sup[:val_rows])
        sup_rows = [r for r in all_rows if r.get("kind", "sup") == "sup"]
        held_out = sup_rows[:48]
        with val_items.open("w", encoding="utf-8") as f:
            for r in held_out:
                if "loss_mask" in r and "segments" in r:
                    item = {
                        "id": r["id"],
                        "task": r.get("source") or "val48",
                        "kind": "nll_mask",
                        "input_ids": r["input_ids"],
                        "loss_start": int(r["loss_start"]),
                        "loss_mask": r["loss_mask"],
                        "segments": r["segments"],
                    }
                else:
                    item = {
                        "id": r["id"],
                        "task": r.get("source") or "val48",
                        "kind": "nll",
                        "input_ids": r["input_ids"],
                        "loss_start": int(r["loss_start"]),
                    }
                f.write(json.dumps(item) + "\n")
        print(f"[offline] Wrote {len(held_out)} exact held-out val rows -> {val_items}", flush=True)

    depths = [int(x) for x in args.depths.split(",")]
    omegas = [float(x) for x in args.omegas.split(",")]
    refs = [x.strip() for x in args.refs.split(",") if x.strip()]

    out_dir = Path(args.out_dir) / f"offline_{ckpt.name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(TRAINER / ".venv/bin/python"),
        str(TRAINER / "tools/loop_eval.py"),
        "--pack", str(WORK / "model"),
        "--entries", str(WORK / "entries_v1"),
        "--items", str(val_items),
        "--out", str(out_dir),
        "--fast",
        "--fast-cache-gb", "32",
        "--batch-tokens", "12288",
        "--control", "T2_w0.0",
        "--arm", "base=base",
        "--arm", f"T1_adapter=loop:{ckpt}@1",
    ]
    for d in depths:
        cmd += ["--arm", f"T{d}_w0.0=loop:{ckpt}@{d}"]
        cmd += ["--arm", f"T{d}_gates0=loop0:{ckpt}@{d}"]
        cmd += ["--arm", f"T{d}_anc=loopanc:{ckpt}@{d}"]
        for om in omegas:
            if om <= 0.0:
                continue
            for ref in refs:
                if d == 2 and ref == "first":
                    continue
                cmd += ["--arm", f"T{d}_w{om:.2f}_{ref}=loopcd:{ckpt}@{d}:{om}:{ref}"]

    print(f"[offline] Grid: {len(depths)} depths x {len(omegas)} omegas ({len(cmd)} args)", flush=True)
    if args.dry_run:
        print("[offline] --dry-run set; command preview:\n" + " ".join(cmd[:24]) + " ...")
        return

    subprocess.run(cmd, check=True)
    summary_p = out_dir / "summary.json"
    if summary_p.is_file():
        print(f"\n[offline] Summary written to {summary_p}")


async def run_live_grid(args: argparse.Namespace) -> None:
    import httpx

    sys.path.insert(0, str(V3_DIR))
    from gen_finance_trading import verify_finance_task
    from gen_gamedev import verify_gamedev_task

    prompts_p = Path(args.prompts)
    all_tasks = [json.loads(ln) for ln in prompts_p.read_text().splitlines() if ln.strip()]

    by_fam: dict[str, list[dict[str, Any]]] = {}
    for t in all_tasks:
        fam = t.get("family", "other")
        if fam == "longctx_repo_audit":
            continue
        by_fam.setdefault(fam, []).append(t)

    slice_tasks: list[dict[str, Any]] = []
    fams = sorted(by_fam.keys())
    idx = 0
    while len(slice_tasks) < args.n_tasks and any(idx < len(by_fam[f]) for f in fams):
        for f in fams:
            if idx < len(by_fam[f]) and len(slice_tasks) < args.n_tasks:
                slice_tasks.append(by_fam[f][idx])
        idx += 1

    efforts = [int(x) for x in args.efforts.split(",")]
    temps = [float(x) for x in args.temps.split(",")]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"live_grid_{args.tag}.json"

    print(
        f"[live] tag={args.tag} url={args.url} tasks={len(slice_tasks)} "
        f"efforts={efforts} temps={temps}",
        flush=True,
    )
    if args.dry_run:
        print("[live] --dry-run set; cells:", [(e, tp) for e in efforts for tp in temps])
        return

    cells: dict[str, Any] = {}
    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=15.0)) as client:
        for eff in efforts:
            for temp in temps:
                cell_key = f"eff{eff}_temp{temp:.1f}"
                solved = 0
                times: list[float] = []
                out_toks_list: list[int] = []
                think_ratios: list[float] = []
                rows: list[dict[str, Any]] = []

                for t in slice_tasks:
                    t0 = time.time()
                    payload = {
                        "model": args.model,
                        "messages": [{"role": "user", "content": t["prompt"]}],
                        "temperature": temp,
                        "top_p": 0.95,
                        "max_tokens": args.max_tokens,
                        "chat_template_kwargs": {
                            "enable_thinking": True,
                            "reasoning_effort": eff,
                        },
                    }
                    resp = await client.post(f"{args.url.rstrip('/')}/chat/completions", json=payload)
                    resp.raise_for_status()
                    dt = time.time() - t0
                    data = resp.json()
                    msg = data["choices"][0]["message"]
                    content = str(msg.get("content") or "")
                    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
                    out_toks = int((data.get("usage") or {}).get("completion_tokens") or 0)

                    if t.get("domain") == "finance_trading":
                        ok, vmsg = await asyncio.to_thread(verify_finance_task, t, content)
                    else:
                        ok, vmsg = await asyncio.to_thread(verify_gamedev_task, t, content)

                    if ok:
                        solved += 1
                    times.append(dt)
                    out_toks_list.append(out_toks)
                    think_ratios.append(len(reasoning) / max(len(content), 1))
                    rows.append({
                        "id": t["id"],
                        "family": t["family"],
                        "ok": ok,
                        "sec": round(dt, 2),
                        "out_toks": out_toks,
                        "think_chars": len(reasoning),
                        "ans_chars": len(content),
                        "msg": vmsg[:120],
                    })
                    print(
                        f"  [{cell_key}] {t['id']:22s} {'PASS' if ok else 'FAIL'} "
                        f"{dt:6.1f}s  out={out_toks:5d}  think/ans={len(reasoning)/max(len(content),1):.2f}x",
                        flush=True,
                    )

                total_s = sum(times)
                total_toks = sum(out_toks_list)
                acc = solved / max(len(slice_tasks), 1)
                wrong = len(slice_tasks) - solved
                net_pts_per_hr = ((solved - wrong) / max(total_s, 1e-6)) * 3600.0
                toks_per_solve = round(total_toks / solved, 1) if solved > 0 else float("inf")
                summary = {
                    "tag": args.tag,
                    "effort": eff,
                    "temp": temp,
                    "solved": solved,
                    "total": len(slice_tasks),
                    "accuracy": round(acc, 4),
                    "total_sec": round(total_s, 2),
                    "median_sec": round(statistics.median(times), 2),
                    "median_out_toks": int(statistics.median(out_toks_list)),
                    "p90_out_toks": int(p90(out_toks_list)),
                    "median_think_ratio": round(statistics.median(think_ratios), 2),
                    "toks_per_solve": toks_per_solve,
                    "net_pts_per_hour_est": round(net_pts_per_hr, 1),
                    "rows": rows,
                }
                cells[cell_key] = summary
                print(
                    f"[SUMMARY {args.tag} {cell_key}] {solved}/{len(slice_tasks)} ({acc*100:.1f}%) | "
                    f"med={summary['median_out_toks']} p90={summary['p90_out_toks']} tok | "
                    f"tok/solve={toks_per_solve} | net_pts/hr={net_pts_per_hr:.1f}\n",
                    flush=True,
                )

    out_json.write_text(json.dumps({"tag": args.tag, "url": args.url, "cells": cells}, indent=2))
    print(f"[live] Saved grid results -> {out_json}", flush=True)


def run_summary(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    files = sorted(out_dir.glob("live_grid_*.json"))
    if not files:
        print(f"No live_grid_*.json files found in {out_dir}")
        return
    rows = []
    for f in files:
        d = json.loads(f.read_text())
        for ckey, c in (d.get("cells") or {}).items():
            rows.append((c["net_pts_per_hour_est"], c["accuracy"], c["tag"], ckey, c))
    rows.sort(reverse=True)
    print(f"{'Tag':24s} {'Cell':14s} {'Acc':8s} {'MedTok':7s} {'P90Tok':7s} {'Tok/Slv':8s} {'NetPts/Hr':9s}")
    print("-" * 82)
    for _, _, tag, ckey, c in rows:
        print(
            f"{tag:24s} {ckey:14s} {c['solved']:2d}/{c['total']:<2d}({c['accuracy']*100:4.0f}%) "
            f"{c['median_out_toks']:6d}  {c['p90_out_toks']:6d}  {str(c['toks_per_solve']):>7s}  {c['net_pts_per_hour_est']:8.1f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Two-Stage (Depth x Omega x Effort x Temp) Grid Search")
    ap.add_argument("--stage", choices=["offline", "live", "summary"], required=True)
    ap.add_argument("--ckpt", default=str(WORK / "runs/v2_super_coda2/ckpt/step-000600"))
    ap.add_argument("--depths", default="2,3,4")
    ap.add_argument("--omegas", default="0.0,0.15,0.25,0.30,0.40")
    ap.add_argument("--refs", default="prev,first")
    ap.add_argument("--url", default="http://127.0.0.1:18092/v1")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--tag", default="v2_600_T2_w0.0")
    ap.add_argument("--efforts", default="25,50,75")
    ap.add_argument("--temps", default="0.0,1.0")
    ap.add_argument("--n-tasks", type=int, default=12)
    ap.add_argument("--prompts", default=str(V3_DIR / "out/v3_all_code_prompts.jsonl"))
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--out-dir", default=str(WORK / "grid_search"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.stage == "offline":
        run_offline_omega_sweep(args)
    elif args.stage == "live":
        asyncio.run(run_live_grid(args))
    else:
        run_summary(args)


if __name__ == "__main__":
    main()
