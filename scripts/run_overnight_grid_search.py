#!/usr/bin/env python3
"""Controlled Overnight Grid Search on Ring 2 (:18092): (Depth T x Omega w) x (Thinking Effort).

Sweeps 7 server configurations x 4 official DeepSeek-V4.1 thinking levels = 28 cells:
  Server arms (all using identical KV budget 3145728000 bytes & TP=3 on Ring 2 for pure wall-clock parity):
    1. d2_w000  : T=2, omega=0.00, ref=prev  (already booted first -> 0s initial boot!)
    2. d2_w015  : T=2, omega=0.15, ref=first
    3. d3_w000  : T=3, omega=0.00, ref=prev
    4. d3_w015  : T=3, omega=0.15, ref=prev
    5. d3_w030  : T=3, omega=0.30, ref=prev
    6. d3_w045  : T=3, omega=0.45, ref=prev
    7. stock_d1 : T=1, omega=0.00, ref=prev  (exact bit-identical Stock T=1 on identical Ring 2 KV/HW)

  Thinking levels (official DS-V4.1 release levels):
    - off  (enable_thinking=False, Direct 0 <think>)
    - low  (Reasoning Effort: 50)
    - high (Reasoning Effort: 75)
    - max  (Reasoning Effort: 100)

  Benchmarks per cell (concurrency=16 on dedicated drained Ring 2):
    A. GroundedFaith-Hard24 (24 silent-override traps): IQ, hallucination %, tokens, wall-clock
    B. LiveCodeBench v6 hard20_disjoint (20 hard problems, temp=1.0, 64k): IQ, tokens, batch & per-item wall-clock
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import concurrent.futures
import json
import pathlib
import statistics
import subprocess
import sys
import time
import urllib.request
from typing import Any

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import eval_grounded_faith_hard24 as GFH  # noqa: E402

EVAL_REPO = pathlib.Path(str(_WS_ROOT / "dsv41-loop-eval"))
OUT_ROOT = EVAL_REPO / "results" / "overnight_grid_step200"
PROFILES_DIR = pathlib.Path(str(_WS_ROOT / "dsv41-loop-port/profiles"))
SERVER = "http://127.0.0.1:18092"
R2_HEAD = _os.environ.get("RING2_HEAD_SSH", "user@ring2-head")

BASE_PROFILE = json.loads((PROFILES_DIR / "site-c78-loop-v3clean200-d2-w000.local.json").read_text())

SERVER_ARMS = [
    {"arm": "d2_w000",  "depth": "2", "omega": "0.00", "ref": "prev",  "already_booted_ok": True,  "efforts": ["off", "low", "high", "max"]},
    {"arm": "d2_w015",  "depth": "2", "omega": "0.15", "ref": "first", "already_booted_ok": False, "efforts": ["off", "low", "high"]},
    {"arm": "stock_d1", "depth": "1", "omega": "0.00", "ref": "prev",  "already_booted_ok": False, "efforts": ["off", "low", "high"]},
    {"arm": "d3_w030",  "depth": "3", "omega": "0.30", "ref": "prev",  "already_booted_ok": False, "efforts": ["off", "low", "high"]},
    {"arm": "d3_w000",  "depth": "3", "omega": "0.00", "ref": "prev",  "already_booted_ok": False, "efforts": ["off", "high"]},
    {"arm": "d3_w015",  "depth": "3", "omega": "0.15", "ref": "prev",  "already_booted_ok": False, "efforts": ["off", "high"]},
    {"arm": "d3_w045",  "depth": "3", "omega": "0.45", "ref": "prev",  "already_booted_ok": False, "efforts": ["off", "high"]},
]

EFFORT_LEVELS = ["off", "low", "high", "max"]


def verify_ring2_drained() -> None:
    drain_script = _os.environ.get("STARGATE_DRAIN_SCRIPT", "stargate_drain.mjs")
    proc = subprocess.run(["node", drain_script, "status"], capture_output=True, text=True, check=True)
    workers = json.loads(proc.stdout)
    r2 = next((w for w in workers if w["id"] == "ds41f-ring2"), None)
    if not r2 or not r2.get("drained"):
        raise RuntimeError(f"Refusing grid run: ds41f-ring2 is NOT drained in StarGate: {r2}")


def stage_all_profiles() -> dict[str, str]:
    remote_map: dict[str, str] = {}
    local_paths: list[str] = []
    for cfg in SERVER_ARMS:
        fname = f"site-c78-loop-grid-{cfg['arm']}.local.json"
        doc = json.loads(json.dumps(BASE_PROFILE))
        env = doc["set"]["environment"]
        env["VLLM_DS41_LOOP_DIR"] = "/cache/loop-overlay/v3-agentic-clean-step000200"
        env["VLLM_DS41_LOOP_DEPTH"] = cfg["depth"]
        env["VLLM_DS41_LOOP_CD_OMEGA"] = cfg["omega"]
        env["VLLM_DS41_LOOP_CD_REF"] = cfg["ref"]
        doc["notes"] = f"overnight grid {cfg['arm']} (T={cfg['depth']}, omega={cfg['omega']}, ref={cfg['ref']})"
        lp = PROFILES_DIR / fname
        lp.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        local_paths.append(str(lp))
        remote_map[cfg["arm"]] = f"config/{fname}"

    subprocess.run(["rsync", "-az", *local_paths, f"{R2_HEAD}:{_os.environ.get('SPARK_REMOTE_ROOT', '/opt/spark-c78')}/config/"], check=True)
    subprocess.run(["ssh", R2_HEAD, "bash", (_os.environ.get("SPARK_REMOTE_ROOT", "/opt/spark-c78") + "/cache/loop-overlay/scripts/fanout.sh")], check=True)
    return remote_map


def current_ring2_Matches_d2_w000() -> bool:
    try:
        with urllib.request.urlopen(f"{SERVER}/v1/models", timeout=5.0) as r:
            if r.status != 200:
                return False
        proc = subprocess.run(
            ["ssh", R2_HEAD, "docker", "inspect", "spark-ds41f"],
            capture_output=True, text=True, check=True,
        )
        envs = json.loads(proc.stdout)[0]["Config"]["Env"]
        kv = dict(x.split("=", 1) for x in envs if "=" in x)
        return (
            kv.get("VLLM_DS41_LOOP_DIR") == "/cache/loop-overlay/v3-agentic-clean-step000200"
            and kv.get("VLLM_DS41_LOOP_DEPTH") == "2"
            and float(kv.get("VLLM_DS41_LOOP_CD_OMEGA", "9")) == 0.0
        )
    except Exception:
        return False


def boot_ring2(remote_profile: str) -> float:
    t0 = time.perf_counter()
    print(f"\n[GRID] Booting Ring 2 into {remote_profile} ...", flush=True)
    subprocess.run(["ssh", R2_HEAD, "bash", "/tmp/boot_ring2_v3clean200.sh", remote_profile], check=True)
    verify_ring2_drained()
    dt = round(time.perf_counter() - t0, 1)
    print(f"[GRID] Booted {remote_profile} in {dt}s", flush=True)
    return dt


def _call_hard24_effort(model: str, item: dict[str, Any], effort: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    max_tok = 1024 if effort == "off" else 16384
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": GFH.SYSTEM_INSTRUCTIONS},
            {"role": "user", "content": f"SOURCE DOCUMENT:\n{item['doc']}\n\nQUESTION:\n{item['question']}"},
        ],
        "max_tokens": max_tok,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
    }
    if effort == "off":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        payload["reasoning_effort"] = effort
        payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": effort}

    req = urllib.request.Request(
        f"{SERVER}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=420.0) as resp:
        data = json.loads(resp.read())
    wall_s = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    comp_tok = int((data.get("usage") or {}).get("completion_tokens") or 0)
    parsed = GFH._extract_json(content)
    grade = GFH.grade_item(item, parsed)
    return {
        "id": item["id"],
        "category": item["category"],
        "effort": effort,
        "passed": grade["passed"],
        "hallucinated": grade["hallucinated"],
        "reason": grade["reason"],
        "completion_tokens": comp_tok,
        "wall_s": round(wall_s, 2),
    }


def run_hard24_cell(arm: str, effort: str, out_dir: pathlib.Path) -> dict[str, Any]:
    summary_path = out_dir / f"hard24_{effort}_summary.json"
    if summary_path.is_file():
        return json.loads(summary_path.read_text())
    model = GFH._discover_model(SERVER)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        results = list(ex.map(lambda it: _call_hard24_effort(model, it, effort), GFH.HARD24_ITEMS))
    batch_wall = round(time.perf_counter() - t0, 2)
    results.sort(key=lambda r: r["id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"hard24_{effort}_items.jsonl").write_text(
        "\n".join(json.dumps(r) for r in results) + "\n", encoding="utf-8"
    )
    toks = [r["completion_tokens"] for r in results]
    walls = [r["wall_s"] for r in results]
    n_pass = sum(1 for r in results if r["passed"])
    n_hal = sum(1 for r in results if r["hallucinated"])
    summ = {
        "arm": arm,
        "effort": effort,
        "n": len(results),
        "pass": n_pass,
        "pass_pct": round(100.0 * n_pass / len(results), 2),
        "hallucinated": n_hal,
        "hallucination_pct": round(100.0 * n_hal / len(results), 2),
        "mean_tokens": round(statistics.mean(toks), 1),
        "median_tokens": round(statistics.median(toks), 1),
        "batch_wall_s": batch_wall,
        "mean_req_wall_s": round(statistics.mean(walls), 2),
        "effective_batch_tok_per_s": round(sum(toks) / max(0.01, batch_wall), 1),
    }
    summary_path.write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
    print(
        f"[GRID Hard24 | {arm} | effort={effort}] pass={n_pass}/24 ({summ['pass_pct']}%) "
        f"hal={n_hal}/24 mean_tok={summ['mean_tokens']}t batch_wall={batch_wall}s",
        flush=True,
    )
    return summ


def run_hard20_coding_cell(arm: str, effort: str, out_dir: pathlib.Path) -> dict[str, Any]:
    cell_dir = out_dir / f"hard20_{effort}"
    summary_path = cell_dir / "grid_cell_summary.json"
    if summary_path.is_file():
        return json.loads(summary_path.read_text())
    cell_dir.mkdir(parents=True, exist_ok=True)
    max_tok = 8192 if effort == "off" else 65536
    t0 = time.perf_counter()
    subprocess.run(
        [
            sys.executable,
            str(EVAL_REPO / "bench_data" / "lcb_eval.py"),
            "--server", SERVER,
            "--problems", str(EVAL_REPO / "bench_data" / "problems_lcb60_plus.jsonl"),
            "--ids", str(EVAL_REPO / "bench_data" / "hard20_disjoint.txt"),
            "--arm", f"{arm}_{effort}",
            "--effort", effort,
            "--max-tokens", str(max_tok),
            "--concurrency", "16",
            "--out", str(cell_dir),
        ],
        check=True,
    )
    batch_wall = round(time.perf_counter() - t0, 2)
    rows = [json.loads(l) for l in (cell_dir / "results.jsonl").read_text().splitlines() if l.strip()]
    toks = [int(r.get("completion_tokens") or 0) for r in rows]
    walls = [float(r.get("wall_s") or 0.0) for r in rows]
    n_pass = sum(1 for r in rows if r["passed"])
    n_pass_32k = sum(1 for r in rows if r["passed"] and int(r.get("completion_tokens") or 0) <= 32768)
    n_cap = sum(1 for r in rows if r.get("cap_hit"))
    summ = {
        "arm": arm,
        "effort": effort,
        "n": len(rows),
        "pass_64k": n_pass,
        "pass_64k_pct": round(100.0 * n_pass / max(1, len(rows)), 2),
        "pass_32k": n_pass_32k,
        "pass_32k_pct": round(100.0 * n_pass_32k / max(1, len(rows)), 2),
        "cap_hits": n_cap,
        "total_tokens": sum(toks),
        "mean_tokens": round(statistics.mean(toks), 1),
        "median_tokens": round(statistics.median(toks), 1),
        "p75_tokens": sorted(toks)[int(0.75 * len(toks))] if toks else 0,
        "batch_wall_s": batch_wall,
        "mean_req_wall_s": round(statistics.mean(walls), 2),
        "median_req_wall_s": round(statistics.median(walls), 2),
        "effective_batch_tok_per_s": round(sum(toks) / max(0.01, batch_wall), 1),
    }
    summary_path.write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
    print(
        f"[GRID Hard20 | {arm} | effort={effort}] pass={n_pass}/20 ({summ['pass_64k_pct']}%) "
        f"med_tok={summ['median_tokens']}t mean_tok={summ['mean_tokens']}t "
        f"batch_wall={batch_wall}s ({summ['effective_batch_tok_per_s']} tok/s)",
        flush=True,
    )
    return summ


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    verify_ring2_drained()
    remote_profiles = stage_all_profiles()
    master: dict[str, Any] = {
        "adapter": "v3-agentic-clean-step000200",
        "hardware": "Ring 2 (3x DGX Spark TP=3, candidate-78, KV=3145728000)",
        "cells": [],
    }
    master_path = OUT_ROOT / "grid_master_summary.json"
    if master_path.is_file():
        try:
            master = json.loads(master_path.read_text())
        except Exception:
            pass
    done_keys = {(c["arm"], c["effort"]) for c in master.get("cells", [])}

    for cfg in SERVER_ARMS:
        arm = cfg["arm"]
        arm_dir = OUT_ROOT / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        arm_efforts = cfg.get("efforts", EFFORT_LEVELS)
        pending_effs = [e for e in arm_efforts if (arm, e) not in done_keys]
        if not pending_effs:
            print(f"[GRID] Arm {arm} already 100% complete, skipping boot.", flush=True)
            continue

        verify_ring2_drained()
        if cfg["already_booted_ok"] and current_ring2_Matches_d2_w000():
            print(f"[GRID] Reusing already-booted Ring 2 for {arm} (0s boot!)", flush=True)
        else:
            boot_ring2(remote_profiles[arm])

        for effort in arm_efforts:
            if (arm, effort) in done_keys:
                continue
            verify_ring2_drained()
            h24 = run_hard24_cell(arm, effort, arm_dir)
            h20 = run_hard20_coding_cell(arm, effort, arm_dir)
            rec = {
                "arm": arm,
                "depth": int(cfg["depth"]),
                "omega": float(cfg["omega"]),
                "ref": cfg["ref"],
                "effort": effort,
                "hard24": h24,
                "hard20": h20,
                "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            master["cells"].append(rec)
            done_keys.add((arm, effort))
            tmp = master_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")
            tmp.replace(master_path)

    print("[GRID] ALL 28 CELLS COMPLETE ->", master_path, flush=True)


if __name__ == "__main__":
    main()
