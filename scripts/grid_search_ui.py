#!/usr/bin/env python3
"""Grid Search Studio — Live Interactive UI for DeepSeek-V4.1 Loop (Depth x Omega x Effort x Temp) Sweeps.

Serves a clean, screenshot-ready dark-mode dashboard on http://127.0.0.1:8766/ with:
  - Hard, non-saturated benchmark suite: LiveCodeBench v6 Hard (AtCoder stdin/stdout, 100% unseen /
    13-gram decontaminated, up to 15 hidden tests each) + 12-Hop Zero-CoT Silent Multi-Hop + optional MIT Finance/GameDev
  - Full interactive parameter picker that auto-syncs to the active run config (zero stale UI state!)
  - Explicit Active Sweep Banner showing exact Adapter, Depths, Omegas, Efforts, Temp, Max Tokens, and Suite
  - Depth-colored Speed vs IQ Pareto Scatter Plot with explicit Legend + Pareto Frontier curve
  - Ranked Cell Leaderboard + click-to-inspect per-task breakdown drawer

Zero M3 Ultra GPU load — runs strictly against live OpenAI-compatible endpoints (Ring 2 / Ring 1).
License: MIT.
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import asyncio
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx

WORK = Path(str(_WS_ROOT / "dsv41-loop-train"))
V3_DIR = WORK / "v3_generators"
OUT_DIR = WORK / "grid_search"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_FILE = OUT_DIR / "ui_runs.json"
HARD_BENCH_FILE = OUT_DIR / "hard_bench_lcbv6.jsonl"

sys.path.insert(0, str(V3_DIR))
from gen_finance_trading import verify_finance_task
from gen_gamedev import verify_gamedev_task
from gen_silent_multihop import verify_silent_multihop

PORT = int(os.environ.get("GRID_UI_PORT", "8766"))

LOCK = threading.Lock()
STATE: dict[str, Any] = {
    "running": False,
    "stop_requested": False,
    "active_run_id": None,
    "current_status": "Idle — choose parameters and click Start Sweep",
    "progress_done": 0,
    "progress_total": 0,
    "current_task": None,
    "live_log": [],
    "runs": [],
}


def _load_history() -> None:
    if HISTORY_FILE.is_file():
        try:
            data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                STATE["runs"] = data
        except Exception:
            pass


def _save_history() -> None:
    try:
        HISTORY_FILE.write_text(json.dumps(STATE["runs"], indent=2), encoding="utf-8")
    except Exception:
        pass


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    with LOCK:
        STATE["live_log"].append(f"[{ts}] {msg}")
        if len(STATE["live_log"]) > 250:
            STATE["live_log"] = STATE["live_log"][-250:]


def _p90(vals: list[int | float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, math.ceil(0.90 * len(s)) - 1)
    return float(s[idx])


def _extract_python(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py|python3)?\s*\n(.*?)```", text or "", flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    if "import " in (text or "") or "def " in (text or "") or "print(" in (text or ""):
        return (text or "").strip()
    return None


def _norm_ws(s: str) -> str:
    return "\n".join(" ".join(ln.split()) for ln in (s or "").strip().splitlines() if ln.strip())


def _verify_lcbv6_hard(task: dict[str, Any], content: str) -> tuple[bool, str]:
    code = _extract_python(content)
    if not code:
        return False, "no_python_block"
    cases = task.get("test_cases") or []
    if not cases:
        return False, "no_test_cases"
    with tempfile.TemporaryDirectory(prefix="grid_lcb6_") as td:
        sol_p = Path(td) / "main.py"
        sol_p.write_text(code, encoding="utf-8")
        passed = 0
        for idx, tc in enumerate(cases, 1):
            try:
                proc = subprocess.run(
                    [sys.executable, str(sol_p)],
                    input=str(tc["input"]),
                    cwd=td,
                    capture_output=True,
                    text=True,
                    timeout=3.5,
                )
            except subprocess.TimeoutExpired:
                return False, f"TLE on case {idx}/{len(cases)}"
            if proc.returncode != 0:
                err = (proc.stderr or "").strip().splitlines()
                tail = err[-1][:100] if err else f"rc={proc.returncode}"
                return False, f"RE case {idx}/{len(cases)}: {tail}"
            if _norm_ws(proc.stdout) != _norm_ws(str(tc["output"])):
                return False, f"WA case {idx}/{len(cases)}"
            passed += 1
        return True, f"AC ({passed}/{len(cases)} tests)"


QUICK_LCBV6_ORDER = [
    "lcb6_abc388_g",   # Simultaneous Kagamimochi 2 (AtCoder G, 15 hidden tests — Goldilocks ~3.7k/11k tok)
    "lcb6_abc393_e",   # GCD of Subset (AtCoder E, 15 hidden tests — ~3.0k/11k tok)
    "lcb6_abc391_g",   # Many LCS (AtCoder G, 15 hidden tests — ~1.6k/2.6k tok)
    "lcb6_arc194_d",   # Reverse Brackets (ARC D, 15 hidden tests — ~8.8k/13.5k tok)
    "lcb6_abc397_g",   # Maximize Distance (AtCoder G, 15 hidden tests)
    "lcb6_abc397_d",   # Cubes (AtCoder D, 15 hidden tests)
    "lcb6_arc196_a",   # Adjacent Delete (ARC A, 15 hidden tests)
    "lcb6_abc394_f",   # Alkane (AtCoder F, 15 hidden tests)
    "lcb6_abc395_f",   # Smooth Occlusion (AtCoder F, 15 hidden tests)
    "lcb6_abc397_f",   # Variety Split Hard (AtCoder F, 15 hidden tests)
    "lcb6_abc390_g",   # Permutation Concatenation (AtCoder G, 15 hidden tests)
    "lcb6_abc398_d",   # Bonfire (AtCoder D, 15 hidden tests)
]


def _load_task_pool(families: list[str], per_family: int) -> list[dict[str, Any]]:
    by_fam: dict[str, list[dict[str, Any]]] = {}
    by_id: dict[str, dict[str, Any]] = {}

    if HARD_BENCH_FILE.is_file():
        for ln in HARD_BENCH_FILE.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            t = json.loads(ln)
            by_fam.setdefault(t.get("family", "other"), []).append(t)
            by_id[t["id"]] = t

    by_fam["lcbv6_quick"] = [by_id[tid] for tid in QUICK_LCBV6_ORDER if tid in by_id]

    code_p = V3_DIR / "out/v3_all_code_prompts.jsonl"
    if code_p.is_file():
        for ln in code_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            t = json.loads(ln)
            by_fam.setdefault(t.get("family", "other"), []).append(t)

    chosen: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for i in range(per_family):
        for fam in families:
            bucket = by_fam.get(fam, [])
            if i < len(bucket) and bucket[i]["id"] not in seen_ids:
                chosen.append(bucket[i])
                seen_ids.add(bucket[i]["id"])
    return chosen


def _verify_task(task: dict[str, Any], content: str) -> tuple[bool, str]:
    dom = task.get("domain", "")
    if dom == "lcbv6_hard":
        return _verify_lcbv6_hard(task, content)
    if dom == "finance_trading":
        return verify_finance_task(task, content)
    if dom == "gamedev":
        return verify_gamedev_task(task, content)
    return verify_silent_multihop(task, content)


def _switch_ring2_depth_omega(depth: int, omega: float) -> tuple[bool, str]:
    _log(f"Switching Ring Two -> Loop={depth}, ω={omega:.2f} (~110s boot)...")
    cmd = [
        "ssh", _os.environ.get("RING2_HEAD_SSH", "user@ring2-head"),
        (
            f"set -e; cd ~/spark-c78; "
            f"python3 -c 'import json; "
            f"p=\"config/site-c78-loop-v2-d2.local.json\"; "
            f"c=json.load(open(p)); "
            f"c[\"set\"][\"environment\"][\"VLLM_DS41_LOOP_DEPTH\"]=\"{depth}\"; "
            f"c[\"set\"][\"environment\"][\"VLLM_DS41_LOOP_CD_OMEGA\"]=\"{omega:.2f}\"; "
            f"json.dump(c, open(\"config/site-c78-loop-grid.local.json\", \"w\"), indent=1)'; "
            f"scp config/site-c78-loop-grid.local.json jordi@127.0.0.1:~/spark-c78/config/site-c78-loop-grid.local.json; "
            f"scp config/site-c78-loop-grid.local.json jordi@127.0.0.1:~/spark-c78/config/site-c78-loop-grid.local.json; "
            f"./bin/spark --cluster-config config/site-c78-loop-grid.local.json cluster stop --apply; "
            f"./bin/spark --cluster-config config/site-c78-loop-grid.local.json cluster start --apply --replace"
        ),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=360)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "")[-300:]
        _log(f"Ring Two switch FAILED: {err}")
        return False, err
    _log(f"Ring Two READY at Loop={depth}, ω={omega:.2f}!")
    return True, "ok"


async def _run_sweep_async(cfg: dict[str, Any], run_record: dict[str, Any]) -> None:
    url = str(cfg["url"]).rstrip("/")
    model = str(cfg.get("model") or "deepseek-v4.1-flash")
    top_p = float(cfg.get("top_p", 0.95))
    max_tokens = int(cfg.get("max_tokens") or 0)
    timeout_s = max(30.0, float(cfg.get("timeout_s") or 300.0))
    concurrency = max(1, min(8, int(cfg.get("concurrency", 1))))
    auto_switch = bool(cfg.get("auto_switch_ring2", False))
    depths = [int(x) for x in cfg.get("depths", [2])]
    omegas = [float(x) for x in cfg.get("omegas", [0.0])]
    efforts = [int(x) for x in cfg.get("efforts", [25, 50, 75])]
    temps = [float(x) for x in cfg.get("temps", [1.0])]
    families = list(cfg.get("families") or [])
    per_family = max(1, int(cfg.get("per_family", 1)))

    tasks = _load_task_pool(families, per_family)
    if not tasks:
        _log("No tasks matched selected families!")
        return

    if auto_switch:
        raw_combos: list[tuple[int, float]] = []
        seen_combos: set[tuple[int, float]] = set()
        # Smart order: T=2 (starts immediately on live Ring 2!), T=1 Stock baseline, T=3, T=4
        ordered_depths = [d for d in (2, 1, 3, 4) if d in depths] + [d for d in depths if d not in (2, 1, 3, 4)]
        for d in ordered_depths:
            arm_omegas = [0.0] if d == 1 else sorted(omegas)
            for om in arm_omegas:
                key = (d, round(float(om), 4))
                if key not in seen_combos:
                    seen_combos.add(key)
                    raw_combos.append(key)
        server_combos = raw_combos
    else:
        server_combos = [(depths[0], omegas[0])]

    skip_first_reboot = bool(cfg.get("skip_first_reboot", False))
    total_evals = len(server_combos) * len(efforts) * len(temps) * len(tasks)
    with LOCK:
        run_record["arm_count"] = len(server_combos)
        run_record["task_count"] = len(tasks)
        run_record["task_labels"] = [f"{t['id']} ({t.get('title') or t['family']})" for t in tasks]
        STATE["progress_done"] = 0
        STATE["progress_total"] = total_evals

    _log(
        f"Starting '{run_record['tag']}': {len(server_combos)} server arms x {len(efforts)} efforts x "
        f"{len(temps)} temps x {len(tasks)} task(s) = {total_evals} runs "
        f"(concurrency={concurrency}, timeout={int(timeout_s)}s, max_tokens={'uncapped' if max_tokens <= 0 else max_tokens})"
    )

    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=15.0)) as client:
        for arm_idx, (depth, omega) in enumerate(server_combos):
            with LOCK:
                if STATE["stop_requested"]:
                    break
            if auto_switch and not (arm_idx == 0 and skip_first_reboot):
                with LOCK:
                    STATE["current_status"] = f"Switching Ring Two -> Loop={depth}, ω={omega:.2f} (~110s)..."
                ok_sw, sw_msg = await asyncio.to_thread(_switch_ring2_depth_omega, depth, omega)
                if not ok_sw:
                    _log(f"Aborting arm Loop={depth}, ω={omega:.2f}: {sw_msg}")
                    continue
            elif auto_switch and arm_idx == 0 and skip_first_reboot:
                _log(f"Reusing live Ring Two at Loop={depth}, ω={omega:.2f} (zero wait!)")

            for eff in efforts:
                for temp in temps:
                    with LOCK:
                        if STATE["stop_requested"]:
                            break
                    cell_id = f"T{depth}_w{omega:.2f}_e{eff}_t{temp:.1f}"
                    cell_rec: dict[str, Any] = {
                        "cell_id": cell_id,
                        "depth": depth,
                        "omega": omega,
                        "effort": eff,
                        "temp": temp,
                        "top_p": top_p,
                        "max_tokens": max_tokens,
                        "solved": 0,
                        "errors": 0,
                        "total": len(tasks),
                        "completed": 0,
                        "accuracy": 0.0,
                        "total_sec": 0.0,
                        "median_sec": 0.0,
                        "median_out_toks": None,
                        "p90_out_toks": None,
                        "median_tok_s": None,
                        "median_think_ratio": None,
                        "toks_per_solve": None,
                        "net_pts_per_hour": 0.0,
                        "rows": [],
                    }
                    with LOCK:
                        run_record["cells"].append(cell_rec)
                        STATE["current_status"] = f"Running {cell_id} (arm {arm_idx+1}/{len(server_combos)})..."

                    async def eval_one(t: dict[str, Any]) -> None:
                        async with sem:
                            with LOCK:
                                if STATE["stop_requested"]:
                                    return
                                STATE["current_task"] = f"{cell_id} · {t['id']}"
                            t0 = time.time()
                            enable_thinking = (t.get("mode", "think") != "direct")
                            payload: dict[str, Any] = {
                                "model": model,
                                "messages": [{"role": "user", "content": t["prompt"]}],
                                "temperature": temp,
                                "top_p": top_p,
                                "chat_template_kwargs": {
                                    "enable_thinking": enable_thinking,
                                    "reasoning_effort": eff,
                                },
                            }
                            if max_tokens > 0:
                                payload["max_tokens"] = max_tokens

                            ok = False
                            is_error = False
                            vmsg = ""
                            out_toks = 0
                            think_chars = 0
                            ans_chars = 0
                            finish_reason = ""
                            try:
                                resp = await client.post(f"{url}/chat/completions", json=payload)
                                resp.raise_for_status()
                                data = resp.json()
                                choice = data["choices"][0]
                                finish_reason = str(choice.get("finish_reason") or "")
                                msg = choice["message"]
                                content = str(msg.get("content") or "")
                                reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
                                out_toks = int((data.get("usage") or {}).get("completion_tokens") or 0)
                                think_chars = len(reasoning)
                                ans_chars = len(content)
                                ok, vmsg = await asyncio.to_thread(_verify_task, t, content)
                            except Exception as e:
                                is_error = True
                                ename = type(e).__name__
                                detail = str(e).strip()[:140]
                                if isinstance(e, httpx.TimeoutException) and not detail:
                                    detail = f"exceeded {int(timeout_s)}s timeout"
                                vmsg = f"ERR ({ename}): {detail}" if detail else f"ERR ({ename})"
                            dt = time.time() - t0

                            row = {
                                "id": t["id"],
                                "family": t["family"],
                                "title": t.get("title", ""),
                                "ok": ok,
                                "is_error": is_error,
                                "sec": round(dt, 2),
                                "out_toks": out_toks,
                                "tok_s": round(out_toks / max(dt, 1e-6), 1) if (not is_error and out_toks > 0) else None,
                                "think_chars": think_chars,
                                "ans_chars": ans_chars,
                                "think_ratio": round(think_chars / max(ans_chars, 1), 2) if not is_error else None,
                                "finish_reason": finish_reason,
                                "msg": vmsg[:200],
                            }
                            with LOCK:
                                cell_rec["rows"].append(row)
                                cell_rec["completed"] = len(cell_rec["rows"])
                                cell_rec["solved"] = sum(1 for r in cell_rec["rows"] if r["ok"])
                                cell_rec["errors"] = sum(1 for r in cell_rec["rows"] if r.get("is_error"))
                                n_done = cell_rec["completed"]
                                cell_rec["accuracy"] = round(cell_rec["solved"] / max(n_done, 1), 4)
                                secs = [r["sec"] for r in cell_rec["rows"]]
                                valid_rows = [r for r in cell_rec["rows"] if not r.get("is_error") and r["out_toks"] > 0]
                                valid_toks = [r["out_toks"] for r in valid_rows]
                                valid_ratios = [r["think_ratio"] for r in valid_rows if r.get("think_ratio") is not None]
                                valid_tps = [r["tok_s"] for r in valid_rows if r.get("tok_s") is not None]
                                cell_rec["total_sec"] = round(sum(secs), 2)
                                cell_rec["median_sec"] = round(statistics.median(secs), 2)
                                cell_rec["median_out_toks"] = int(statistics.median(valid_toks)) if valid_toks else None
                                cell_rec["p90_out_toks"] = int(_p90(valid_toks)) if valid_toks else None
                                cell_rec["median_tok_s"] = round(statistics.median(valid_tps), 1) if valid_tps else None
                                cell_rec["median_think_ratio"] = (
                                    round(statistics.median(valid_ratios), 2) if valid_ratios else None
                                )
                                cell_rec["toks_per_solve"] = (
                                    round(sum(valid_toks) / cell_rec["solved"], 1) if (cell_rec["solved"] > 0 and valid_toks) else None
                                )
                                # Single-stream efficiency: solved/hr (pure positive velocity) and net (solved-wrong)/hr
                                wrong = n_done - cell_rec["solved"]
                                cell_rec["net_pts_per_hour"] = round(
                                    ((cell_rec["solved"] - wrong) / max(cell_rec["total_sec"], 1e-6)) * 3600.0, 1
                                )
                                cell_rec["solved_per_hour"] = round(
                                    (cell_rec["solved"] / max(cell_rec["total_sec"], 1e-6)) * 3600.0, 1
                                )
                                STATE["progress_done"] += 1
                                _save_history()

                            _log(
                                f"{cell_id} | {t['id']} -> {'PASS' if ok else ('ERR' if is_error else 'FAIL')} "
                                f"({dt:.1f}s, {out_toks} tok, {vmsg})"
                            )

                    await asyncio.gather(*(eval_one(t) for t in tasks))
                    _log(
                        f"CELL DONE {cell_id}: {cell_rec['solved']}/{cell_rec['completed']} "
                        f"({cell_rec['accuracy']*100:.1f}%) | med={cell_rec['median_sec']}s / "
                        f"{cell_rec['median_out_toks'] if cell_rec['median_out_toks'] is not None else '—'} tok"
                        + (f" ({cell_rec['median_tok_s']} tok/s)" if cell_rec['median_tok_s'] else "")
                        + f" | net={cell_rec['net_pts_per_hour']} pts/hr"
                    )


def _worker_thread(cfg: dict[str, Any], run_record: dict[str, Any]) -> None:
    try:
        asyncio.run(_run_sweep_async(cfg, run_record))
    except Exception as e:
        _log(f"Sweep crashed: {e}")
    finally:
        with LOCK:
            run_record["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            run_record["status"] = "stopped" if STATE["stop_requested"] else "completed"
            STATE["running"] = False
            STATE["stop_requested"] = False
            STATE["current_task"] = None
            STATE["current_status"] = f"Finished '{run_record['tag']}' ({run_record['status']})"
            _save_history()


def _probe_endpoint(url: str) -> dict[str, Any]:
    try:
        r = httpx.get(f"{url.rstrip('/')}/models", timeout=3.0)
        models = [m["id"] for m in r.json().get("data", [])] if r.status_code == 200 else []
        return {"ok": r.status_code == 200, "models": models}
    except Exception as e:
        return {"ok": False, "error": str(e)[:120]}


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>DeepSeek-V4.1 Loop Grid Search Studio</title>
<style>
  :root {
    --bg: #0b0e14; --card: #121722; --card2: #171e2d; --border: #232d42;
    --fg: #e6edf7; --muted: #8b9bb4; --accent: #58a6ff; --green: #3fb950;
    --red: #f85149; --purple: #bc8cff; --amber: #d29922; --cyan: #39c5cf;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: var(--bg); color: var(--fg); font-size: 13px; }
  header { display: flex; justify-content: space-between; align-items: center; padding: 14px 22px;
           border-bottom: 1px solid var(--border); background: #0e131d; }
  header h1 { margin: 0; font-size: 17px; font-weight: 700; letter-spacing: -0.01em; }
  .pill { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px;
          font-size: 11px; font-weight: 600; border: 1px solid var(--border); background: var(--card); }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
  .dot.ok { background: var(--green); box-shadow: 0 0 8px var(--green); }
  .dot.run { background: var(--accent); box-shadow: 0 0 8px var(--accent); animation: pulse 1.2s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }

  .layout { display: grid; grid-template-columns: 340px 1fr; gap: 16px; padding: 16px 20px; max-width: 1700px; margin: 0 auto; }
  @media (max-width: 1050px) { .layout { grid-template-columns: 1fr; } }

  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; margin-bottom: 14px; }
  .card h2 { margin: 0 0 10px 0; font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }

  .spec-banner { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 10px;
                 background: linear-gradient(135deg, rgba(88,166,255,0.08), rgba(188,140,255,0.06));
                 border: 1px solid rgba(88,166,255,0.3); border-radius: 12px; padding: 12px 16px; margin-bottom: 14px; }
  .spec-item .k { font-size: 10px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 700; }
  .spec-item .v { font-size: 13px; font-weight: 700; color: #fff; margin-top: 2px; }

  label.fld { display: block; margin-bottom: 10px; }
  label.fld span.lbl { display: block; font-size: 11px; color: var(--muted); margin-bottom: 4px; font-weight: 600; }
  input[type=text], input[type=number], select {
    width: 100%; background: var(--bg); color: var(--fg); border: 1px solid var(--border);
    border-radius: 7px; padding: 7px 9px; font-size: 12px; outline: none;
  }
  input:focus, select:focus { border-color: var(--accent); }

  .chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 4px; }
  .chip { display: inline-flex; align-items: center; gap: 5px; padding: 4px 9px; border-radius: 7px;
          background: var(--card2); border: 1px solid var(--border); cursor: pointer; font-size: 12px; user-select: none; }
  .chip input { accent-color: var(--accent); cursor: pointer; }
  .chip.checked { border-color: var(--accent); background: rgba(88,166,255,0.16); color: #fff; }

  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .btn-row { display: flex; gap: 8px; margin-top: 10px; }
  button { border: none; border-radius: 8px; padding: 9px 14px; font-size: 12px; font-weight: 700; cursor: pointer; transition: 0.12s; }
  button.primary { background: var(--accent); color: #06101d; flex: 1; }
  button.primary:disabled { opacity: 0.4; cursor: not-allowed; }
  button.danger { background: rgba(248,81,73,0.18); color: var(--red); border: 1px solid rgba(248,81,73,0.4); }
  button.ghost { background: var(--card2); color: var(--muted); border: 1px solid var(--border); }

  .progress-wrap { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; height: 10px; overflow: hidden; margin: 8px 0; }
  .progress-bar { height: 100%; background: linear-gradient(90deg, var(--accent), var(--green)); width: 0%; transition: width 0.3s; }

  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th { text-align: left; color: var(--muted); font-weight: 600; padding: 7px 8px; border-bottom: 1px solid var(--border); font-size: 11px; }
  td { padding: 7px 8px; border-bottom: 1px solid rgba(35,45,66,0.6); }
  tr.cell-row { cursor: pointer; }
  tr.cell-row:hover { background: rgba(88,166,255,0.08); }
  tr.cell-row.selected { background: rgba(88,166,255,0.16); }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .pass { color: var(--green); font-weight: 700; }
  .fail { color: var(--red); font-weight: 700; }
  .badge { padding: 2px 7px; border-radius: 5px; font-size: 11px; font-weight: 700; }
  .b-t1 { background: rgba(139,155,180,0.2); color: #cbd5e1; }
  .b-t2 { background: rgba(88,166,255,0.2); color: #79c0ff; }
  .b-t3 { background: rgba(63,185,80,0.2); color: #56d364; }
  .b-t4 { background: rgba(188,140,255,0.2); color: #d2a8ff; }

  .logbox { background: #07090e; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; color: #9fb1cc;
            height: 220px; overflow-y: auto; white-space: pre-wrap; }
  svg { width: 100%; height: auto; display: block; }
  .hint { font-size: 11px; color: var(--muted); margin-top: 3px; line-height: 1.4; }
  .top-grid { display: grid; grid-template-columns: 1.3fr 1fr; gap: 14px; }
  @media (max-width: 1250px) { .top-grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <div>
    <h1>DeepSeek-V4.1 Loop Adapter — Speed &times; Efficiency &times; Intelligence Grid Studio</h1>
    <div style="font-size:11px;color:var(--muted);margin-top:2px;">
      Decontaminated LiveCodeBench v6 Hard (AtCoder) &amp; 12-Hop Zero-CoT &middot; Ring Two TP3 (Lossless MXFP4)
    </div>
  </div>
  <div style="display:flex;gap:10px;align-items:center;">
    <span class="pill" id="ep-pill"><span class="dot" id="ep-dot"></span><span id="ep-txt">Checking Ring 2...</span></span>
    <span class="pill" id="run-pill"><span class="dot" id="run-dot"></span><span id="run-txt">Idle</span></span>
  </div>
</header>

<div class="layout">
  <!-- LEFT CONTROL PANEL -->
  <div>
    <div class="card">
      <h2>1. Endpoint &amp; Loop Server</h2>
      <label class="fld">
        <span class="lbl">Target Endpoint</span>
        <select id="ep-preset" onchange="applyPreset()">
          <option value="http://127.0.0.1:18092/v1">Ring 2 · v2-super-coda2@400 (:18092/v1)</option>
          <option value="http://127.0.0.1:18091/v1">Ring 1 · Stock CED=2560 (:18091/v1)</option>
          <option value="custom">Custom URL...</option>
        </select>
      </label>
      <label class="fld">
        <span class="lbl">Base URL</span>
        <input type="text" id="url" value="http://127.0.0.1:18092/v1">
      </label>
      <div class="row2">
        <label class="fld">
          <span class="lbl">Run Tag</span>
          <input type="text" id="tag" value="v2_400_rough_grid">
        </label>
        <label class="fld">
          <span class="lbl">Concurrency</span>
          <input type="number" id="concurrency" value="1" min="1" max="8">
        </label>
      </div>

      <label class="chip" id="auto-switch-wrap" style="width:100%;margin-bottom:8px;">
        <input type="checkbox" id="auto-switch" checked>
        <span>Auto-reboot Ring 2 across Depth &times; Omega</span>
      </label>

      <label class="fld">
        <span class="lbl">Loop Depth (T) — T=1 Stock auto-deduped to &omega;=0</span>
        <div class="chips" id="depths-box"></div>
      </label>
      <label class="fld">
        <span class="lbl">LoopCD-Hidden Omega (&omega;)</span>
        <div class="chips" id="omegas-box"></div>
      </label>
    </div>

    <div class="card">
      <h2>2. Thinking &amp; Sampling Grid</h2>
      <label class="fld">
        <span class="lbl">Reasoning Effort</span>
        <div class="chips" id="efforts-box"></div>
      </label>
      <label class="fld">
        <span class="lbl">Temperature</span>
        <div class="chips" id="temps-box"></div>
      </label>
      <div class="row2">
        <label class="fld">
          <span class="lbl">Top-p</span>
          <input type="number" id="top_p" value="0.95" step="0.01" min="0.1" max="1.0">
        </label>
        <label class="fld">
          <span class="lbl">Timeout (s)</span>
          <input type="number" id="timeout_s" value="300" step="30" min="30" max="1200">
        </label>
      </div>
      <label class="fld">
        <span class="lbl">Max Tokens (0 = Uncapped)</span>
        <input type="number" id="max_tokens" value="0" step="4096" min="0">
      </label>
    </div>

    <div class="card">
      <h2>3. Hard Benchmark Suite</h2>
      <label class="fld">
        <span class="lbl">Selected Hard Sets</span>
        <div class="chips" id="fams-box"></div>
      </label>
      <label class="fld">
        <span class="lbl">Tasks per selected set</span>
        <input type="number" id="per_family" value="1" min="1" max="12">
      </label>
      <div id="grid-est" class="hint" style="color:var(--cyan);font-weight:600;"></div>

      <div class="btn-row">
        <button class="primary" id="btn-start" onclick="startSweep()">&#9654; Start Hard Sweep</button>
        <button class="danger" id="btn-stop" onclick="stopSweep()" disabled>&#9632; Stop</button>
      </div>
      <div class="btn-row">
        <button class="ghost" style="flex:1;" onclick="probeEndpoint()">Check Endpoint</button>
        <button class="ghost" style="flex:1;" onclick="clearHistory()">Wipe Data</button>
      </div>
    </div>
  </div>

  <!-- RIGHT RESULTS DASHBOARD -->
  <div>
    <!-- CRYSTAL-CLEAR ACTIVE TEST SPEC BANNER FOR SCREENSHOTS -->
    <div class="spec-banner" id="spec-banner">
      <div class="spec-item"><div class="k">Adapter &amp; Hardware</div><div class="v" id="sp-model">v2-super-coda2@400 · Ring 2 TP3</div></div>
      <div class="spec-item"><div class="k">Benchmark Suite</div><div class="v" id="sp-suite">LCBv6 Hard + 12-Hop Zero-CoT</div></div>
      <div class="spec-item"><div class="k">Loop Depth &times; Omega</div><div class="v" id="sp-to">—</div></div>
      <div class="spec-item"><div class="k">Effort &middot; Temp &middot; Budget</div><div class="v" id="sp-et">—</div></div>
    </div>

    <div class="card">
      <h2>
        <span>Live Sweep Progress</span>
        <span id="prog-count" style="color:var(--accent);">0 / 0</span>
      </h2>
      <div id="status-line" style="font-size:13px;font-weight:600;">Idle</div>
      <div class="progress-wrap"><div class="progress-bar" id="prog-bar"></div></div>
      <div id="cur-task" style="font-size:11px;color:var(--muted);min-height:16px;"></div>
    </div>

    <div class="top-grid">
      <div class="card">
        <h2>
          <span>Speed &times; Intelligence Pareto Plot</span>
          <span style="font-size:10px;color:var(--muted);">Bubble size = Median Tokens</span>
        </h2>
        <svg id="scatter" viewBox="0 0 560 285"></svg>
      </div>
      <div class="card">
        <h2>Live Verifier Feed</h2>
        <div class="logbox" id="logbox"></div>
      </div>
    </div>

    <div class="card">
      <h2>
        <span>Ranked Cell Leaderboard (Click any row to inspect per-task results)</span>
        <span style="font-size:11px;color:var(--muted);">Sorted by Accuracy &rarr; Speed</span>
      </h2>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Cell</th>
              <th>Depth</th>
              <th>&omega;</th>
              <th>Effort</th>
              <th class="num">Accuracy</th>
              <th class="num">Med Sec</th>
              <th class="num">Med Tok</th>
              <th class="num">Tok/s</th>
              <th class="num">P90 Tok</th>
              <th class="num">Think/Ans</th>
              <th class="num">Tok / Solve</th>
              <th class="num">Solved/Hr</th>
              <th class="num">Net Pts/Hr</th>
            </tr>
          </thead>
          <tbody id="cell-tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="card" id="detail-card" style="display:none;">
      <h2 id="detail-title">Per-Task Breakdown</h2>
      <table>
        <thead>
          <tr>
            <th>Task ID</th>
            <th>Title / Set</th>
            <th>Verdict</th>
            <th class="num">Sec</th>
            <th class="num">Out Tok</th>
            <th class="num">Think/Ans</th>
            <th>Verifier Detail</th>
          </tr>
        </thead>
        <tbody id="detail-tbody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const DEPTHS = [1, 2, 3, 4];
const OMEGAS = [0.0, 0.15, 0.25, 0.30, 0.40];
const EFFORTS = [25, 50, 75, 100];
const TEMPS = [0.0, 0.6, 1.0];
const FAMILIES = [
  ["lcbv6_quick", "LCBv6 Hard · Quick Orientation"],
  ["lcbv6_hard_a", "LCBv6 Hard · Set A (AtCoder)"],
  ["lcbv6_hard_b", "LCBv6 Hard · Set B (AtCoder)"],
  ["lcbv6_hard_c", "LCBv6 Hard · Set C (AtCoder)"],
  ["silent_multihop_12", "12-Hop Zero-CoT (Latent)"],
  ["backtest_audit", "MIT Finance: Backtest"],
  ["lob_engine", "MIT Finance: LOB"],
  ["derivatives_risk", "MIT Finance: Greeks"],
  ["gameloop_audit", "MIT GameDev: ECS"],
  ["math_physics_ai", "MIT GameDev: Ray/A*"],
  ["perf_spatial", "MIT GameDev: Spatial>=5x"],
];

let selectedCellKey = null;
let lastState = null;
let syncedRunId = null;

function buildChips(containerId, items, defaults) {
  const box = document.getElementById(containerId);
  box.innerHTML = "";
  for (const it of items) {
    const val = Array.isArray(it) ? it[0] : it;
    const label = Array.isArray(it) ? it[1] : String(it);
    const checked = defaults.includes(val);
    const el = document.createElement("label");
    el.className = "chip" + (checked ? " checked" : "");
    el.innerHTML = `<input type="checkbox" value="${val}" ${checked ? "checked" : ""}><span>${label}</span>`;
    el.querySelector("input").addEventListener("change", (e) => {
      el.classList.toggle("checked", e.target.checked);
      updateEstimate();
    });
    box.appendChild(el);
  }
}

function setChecked(containerId, vals) {
  const strVals = new Set(vals.map(v => String(v)));
  document.querySelectorAll(`#${containerId} label.chip`).forEach(lbl => {
    const inp = lbl.querySelector("input");
    const hit = strVals.has(String(inp.value)) || strVals.has(String(Number(inp.value)));
    inp.checked = hit;
    lbl.classList.toggle("checked", hit);
  });
}

function getChecked(containerId, parseFn = (x) => x) {
  return [...document.querySelectorAll(`#${containerId} input:checked`)].map(i => parseFn(i.value));
}

function syncPanelFromRun(run) {
  if (!run || !run.config || syncedRunId === run.run_id) return;
  syncedRunId = run.run_id;
  const c = run.config;
  if (c.url) document.getElementById("url").value = c.url;
  if (c.tag) document.getElementById("tag").value = c.tag;
  if (c.concurrency) document.getElementById("concurrency").value = c.concurrency;
  if (c.top_p !== undefined) document.getElementById("top_p").value = c.top_p;
  if (c.timeout_s !== undefined) document.getElementById("timeout_s").value = c.timeout_s;
  if (c.max_tokens !== undefined) document.getElementById("max_tokens").value = c.max_tokens;
  if (c.per_family !== undefined) document.getElementById("per_family").value = c.per_family;
  const sw = document.getElementById("auto-switch");
  sw.checked = !!c.auto_switch_ring2;
  document.getElementById("auto-switch-wrap").classList.toggle("checked", sw.checked);
  if (c.depths) setChecked("depths-box", c.depths);
  if (c.omegas) setChecked("omegas-box", c.omegas);
  if (c.efforts) setChecked("efforts-box", c.efforts);
  if (c.temps) setChecked("temps-box", c.temps);
  if (c.families) setChecked("fams-box", c.families);
  updateEstimate();
}

function applyPreset() {
  const v = document.getElementById("ep-preset").value;
  if (v !== "custom") document.getElementById("url").value = v;
  probeEndpoint();
}

function updateEstimate() {
  const autoSw = document.getElementById("auto-switch").checked;
  document.getElementById("auto-switch-wrap").classList.toggle("checked", autoSw);
  const ds = getChecked("depths-box", Number);
  const oms = getChecked("omegas-box", Number);
  const effs = getChecked("efforts-box", Number);
  const tps = getChecked("temps-box", Number);
  const fams = getChecked("fams-box");
  const pf = Math.max(1, Number(document.getElementById("per_family").value || 1));
  let srvN = 1;
  if (autoSw) {
    srvN = 0;
    for (const d of ds) srvN += (d === 1 ? 1 : oms.length);
  }
  const cells = srvN * effs.length * tps.length;
  const runs = cells * fams.length * pf;
  document.getElementById("grid-est").textContent =
    `${srvN} server arm(s) × ${effs.length * tps.length} cell(s) = ${cells} cells (${runs} hard evals)`;
}

async function probeEndpoint() {
  const url = document.getElementById("url").value.trim();
  const r = await fetch(`/api/probe?url=${encodeURIComponent(url)}`).then(x => x.json());
  const dot = document.getElementById("ep-dot");
  const txt = document.getElementById("ep-txt");
  if (r.ok) {
    dot.className = "dot ok";
    txt.textContent = `Online · ${(r.models || []).join(", ") || "ready"}`;
  } else {
    dot.className = "dot";
    txt.textContent = `Offline (${r.error || "unreachable"})`;
  }
}

async function startSweep() {
  const payload = {
    url: document.getElementById("url").value.trim(),
    tag: document.getElementById("tag").value.trim() || "hard_sweep",
    concurrency: Number(document.getElementById("concurrency").value || 4),
    auto_switch_ring2: document.getElementById("auto-switch").checked,
    depths: getChecked("depths-box", Number),
    omegas: getChecked("omegas-box", Number),
    efforts: getChecked("efforts-box", Number),
    temps: getChecked("temps-box", Number),
    top_p: Number(document.getElementById("top_p").value || 0.95),
    timeout_s: Number(document.getElementById("timeout_s").value || 300),
    max_tokens: Number(document.getElementById("max_tokens").value || 0),
    families: getChecked("fams-box"),
    per_family: Number(document.getElementById("per_family").value || 1),
  };
  if (!payload.efforts.length || !payload.temps.length || !payload.families.length || !payload.depths.length || !payload.omegas.length) {
    alert("Select at least one Depth, Omega, Effort, Temp, and Task Set!");
    return;
  }
  const res = await fetch("/api/start", {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)
  }).then(x => x.json());
  if (!res.ok) alert(res.error || "Failed to start");
  syncedRunId = null;
  poll();
}

async function stopSweep() {
  await fetch("/api/stop", {method: "POST"});
  poll();
}

async function clearHistory() {
  if (!confirm("Wipe all saved sweep data?")) return;
  await fetch("/api/clear", {method: "POST"});
  selectedCellKey = null;
  syncedRunId = null;
  document.getElementById("detail-card").style.display = "none";
  poll();
}

function drawScatter(allCells) {
  const svg = document.getElementById("scatter");
  const W = 560, H = 285, pl = 46, pr = 22, pt = 30, pb = 36;
  const pw = W - pl - pr, ph = H - pt - pb;
  const pts = allCells.filter(c => c.completed > 0);
  if (!pts.length) {
    svg.innerHTML = `<text x="${W/2}" y="${H/2}" fill="#6e7f99" text-anchor="middle" font-size="12">Waiting for first completed hard cell...</text>`;
    return;
  }
  const maxSec = Math.max(30, ...pts.map(p => p.median_sec)) * 1.18;
  const xOf = s => pl + (s / maxSec) * pw;
  const yOf = a => pt + (1 - a) * ph;

  let out = "";
  // Legend at top
  const dColors = {1: "#94a3b8", 2: "#58a6ff", 3: "#3fb950", 4: "#bc8cff"};
  const dNames = {1: "T=1 Stock", 2: "T=2 Loop", 3: "T=3 Loop", 4: "T=4 Loop"};
  let lx = pl;
  for (const d of [1, 2, 3, 4]) {
    out += `<circle cx="${lx}" cy="12" r="4.5" fill="${dColors[d]}"/>`;
    out += `<text x="${lx+8}" y="15" fill="#cbd5e1" font-size="10.5">${dNames[d]}</text>`;
    lx += 88;
  }

  for (let i = 0; i <= 4; i++) {
    const yy = pt + (ph * i / 4);
    const pct = 100 - i * 25;
    out += `<line x1="${pl}" y1="${yy}" x2="${W-pr}" y2="${yy}" stroke="#1f293d" stroke-dasharray="3,3"/>`;
    out += `<text x="${pl-6}" y="${yy+4}" fill="#8b9bb4" font-size="10" text-anchor="end">${pct}%</text>`;
  }
  for (let i = 0; i <= 4; i++) {
    const xx = pl + (pw * i / 4);
    const sec = Math.round(maxSec * i / 4);
    out += `<line x1="${xx}" y1="${pt}" x2="${xx}" y2="${H-pb}" stroke="#1f293d" stroke-dasharray="3,3"/>`;
    out += `<text x="${xx}" y="${H-pb+14}" fill="#8b9bb4" font-size="10" text-anchor="middle">${sec}s</text>`;
  }
  out += `<text x="${pl+pw/2}" y="${H-4}" fill="#8b9bb4" font-size="10.5" text-anchor="middle">Median Seconds / Hard Task (faster &larr;)</text>`;

  // Pareto frontier (minimize median_sec, maximize accuracy)
  const bySpeed = [...pts].sort((a, b) => a.median_sec - b.median_sec || b.accuracy - a.accuracy);
  const pareto = [];
  let bestAcc = -1;
  for (const p of bySpeed) {
    if (p.accuracy > bestAcc) {
      pareto.push(p);
      bestAcc = p.accuracy;
    }
  }
  if (pareto.length >= 2) {
    const dStr = pareto.map((p, i) => `${i===0?'M':'L'}${xOf(p.median_sec).toFixed(1)},${yOf(p.accuracy).toFixed(1)}`).join(" ");
    out += `<path d="${dStr}" fill="none" stroke="#39c5cf" stroke-width="1.6" stroke-dasharray="5,4" opacity="0.75"/>`;
  }

  for (const c of pts) {
    const cx = xOf(c.median_sec);
    const cy = yOf(c.accuracy);
    const r = Math.max(5.5, Math.min(13, 4.5 + Math.sqrt((c.median_out_toks || 200) / 500)));
    const col = dColors[c.depth] || "#58a6ff";
    const lbl = c.depth === 1 ? `T1 e${c.effort}` : `T${c.depth} ω${c.omega} e${c.effort}`;
    out += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${col}" fill-opacity="0.82" stroke="#fff" stroke-width="1.1">
      <title>${c.cell_id}&#10;Acc: ${(c.accuracy*100).toFixed(1)}% (${c.solved}/${c.completed})&#10;Med: ${c.median_sec}s · ${c.median_out_toks} tok&#10;Tok/Solve: ${c.toks_per_solve ?? "—"} · Solved/Hr: ${c.solved_per_hour ?? "—"}</title>
    </circle>`;
    out += `<text x="${cx}" y="${cy - r - 3.5}" fill="#e6edf7" font-size="9.5" text-anchor="middle">${lbl}</text>`;
  }
  svg.innerHTML = out;
}

function render(st) {
  lastState = st;
  const latestRun = (st.runs && st.runs.length) ? st.runs[st.runs.length - 1] : null;
  if (latestRun) {
    syncPanelFromRun(latestRun);
    const c = latestRun.config || {};
    document.getElementById("sp-model").textContent = `${latestRun.tag} · Ring 2 TP3`;
    const fams = (c.families || []).join(", ");
    const labels = latestRun.task_labels || [];
    const suiteText = (labels.length > 0 && labels.length <= 2)
      ? `${labels.length} task${labels.length > 1 ? "s" : ""}: ${labels.join(", ")}`
      : `${latestRun.task_count || "?"} hard tasks (${fams})`;
    document.getElementById("sp-suite").textContent = suiteText;
    document.getElementById("sp-to").textContent = `T=[${(c.depths||[]).join(",")}] × ω=[${(c.omegas||[]).join(", ")}] (${latestRun.arm_count || "?"} arms)`;
    document.getElementById("sp-et").textContent = `Effort=[${(c.efforts||[]).join(",")}] · Temp=${(c.temps||[]).join(",")} · Timeout=${c.timeout_s || 300}s · ${c.max_tokens > 0 ? c.max_tokens + " tok" : "Uncapped"}`;
  }

  const runDot = document.getElementById("run-dot");
  const runTxt = document.getElementById("run-txt");
  runDot.className = "dot" + (st.running ? " run" : "");
  runTxt.textContent = st.running ? "Running" : "Idle";
  document.getElementById("btn-start").disabled = st.running;
  document.getElementById("btn-stop").disabled = !st.running;

  document.getElementById("status-line").textContent = st.current_status || "Idle";
  const pct = st.progress_total > 0 ? Math.round((st.progress_done / st.progress_total) * 100) : 0;
  document.getElementById("prog-bar").style.width = pct + "%";
  document.getElementById("prog-count").textContent = `${st.progress_done} / ${st.progress_total} (${pct}%)`;
  document.getElementById("cur-task").textContent = st.current_task ? `Active: ${st.current_task}` : "";

  const lb = document.getElementById("logbox");
  const atBottom = lb.scrollHeight - lb.scrollTop - lb.clientHeight < 30;
  lb.textContent = (st.live_log || []).join("\n");
  if (atBottom) lb.scrollTop = lb.scrollHeight;

  const allCells = [];
  for (const run of (st.runs || []).slice().reverse()) {
    for (const c of (run.cells || [])) {
      allCells.push({...c, _tag: run.tag, _run_id: run.run_id, _key: `${run.run_id}:${c.cell_id}`});
    }
  }
  // Sort by Accuracy desc, then Median Sec asc (Speed x IQ!)
  allCells.sort((a, b) => (b.accuracy - a.accuracy) || ((a.median_sec || 9999) - (b.median_sec || 9999)));
  drawScatter(allCells);

  const tb = document.getElementById("cell-tbody");
  tb.innerHTML = allCells.map(c => `
    <tr class="cell-row ${selectedCellKey === c._key ? "selected" : ""}" onclick="selectCell('${c._key}')">
      <td><code>${c.cell_id}</code></td>
      <td><span class="badge b-t${c.depth}">T=${c.depth}</span></td>
      <td>${Number(c.omega).toFixed(2)}</td>
      <td><b>${c.effort}</b></td>
      <td class="num"><span class="${c.accuracy >= 0.7 ? 'pass' : (c.accuracy < 0.4 ? 'fail' : '')}">${c.solved}/${c.completed} (${(c.accuracy*100).toFixed(0)}%)${c.errors > 0 ? ` · ${c.errors} err` : ""}</span></td>
      <td class="num">${c.median_sec}s</td>
      <td class="num">${c.median_out_toks !== null && c.median_out_toks !== undefined ? c.median_out_toks : "—"}</td>
      <td class="num">${c.median_tok_s !== null && c.median_tok_s !== undefined ? c.median_tok_s : "—"}</td>
      <td class="num">${c.p90_out_toks !== null && c.p90_out_toks !== undefined ? c.p90_out_toks : "—"}</td>
      <td class="num">${c.median_think_ratio !== null && c.median_think_ratio !== undefined ? c.median_think_ratio + "x" : "—"}</td>
      <td class="num">${c.toks_per_solve ?? "—"}</td>
      <td class="num" style="color:var(--green);font-weight:700;">${c.solved_per_hour ?? "—"}</td>
      <td class="num" style="color:var(--cyan);font-weight:700;">${c.net_pts_per_hour}</td>
    </tr>
  `).join("");

  if (selectedCellKey) {
    const found = allCells.find(c => c._key === selectedCellKey);
    if (found) renderDetail(found);
  }
}

function selectCell(key) {
  selectedCellKey = key;
  if (lastState) render(lastState);
}

function renderDetail(cell) {
  document.getElementById("detail-card").style.display = "block";
  document.getElementById("detail-title").textContent = `Per-Task Breakdown · ${cell.cell_id} (${cell.solved}/${cell.completed} solved)`;
  document.getElementById("detail-tbody").innerHTML = (cell.rows || []).map(r => `
    <tr>
      <td><code>${r.id}</code></td>
      <td>${r.title || r.family}</td>
      <td class="${r.ok ? 'pass' : 'fail'}">${r.ok ? 'PASS' : 'FAIL'}</td>
      <td class="num">${r.sec}s</td>
      <td class="num">${r.out_toks > 0 ? r.out_toks : "—"}</td>
      <td class="num">${r.think_ratio !== null && r.think_ratio !== undefined ? r.think_ratio + "x" : "—"}</td>
      <td style="color:var(--muted);max-width:340px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${(r.msg||'').replace(/"/g,'&quot;')}">${r.msg || ""}</td>
    </tr>
  `).join("");
}

async function poll() {
  try {
    const st = await fetch("/api/state").then(x => x.json());
    render(st);
  } catch (e) {}
}

buildChips("depths-box", DEPTHS, [1, 2, 3, 4]);
buildChips("omegas-box", OMEGAS, [0.0, 0.15, 0.25, 0.30, 0.40]);
buildChips("efforts-box", EFFORTS, [25, 50, 75]);
buildChips("temps-box", TEMPS, [1.0]);
buildChips("fams-box", FAMILIES, ["lcbv6_quick"]);
document.getElementById("auto-switch").addEventListener("change", updateEstimate);
document.getElementById("per_family").addEventListener("input", updateEstimate);
updateEstimate();
probeEndpoint();
poll();
setInterval(poll, 2000);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            raw = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if u.path == "/api/state":
            with LOCK:
                snap = json.loads(json.dumps(STATE))
            self._send_json(snap)
            return
        if u.path == "/api/probe":
            qs = parse_qs(u.query)
            ep = (qs.get("url") or ["http://127.0.0.1:18092/v1"])[0]
            self._send_json(_probe_endpoint(ep))
            return
        self.send_error(404)

    def do_POST(self) -> None:
        u = urlparse(self.path)
        clen = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(clen).decode("utf-8")) if clen > 0 else {}

        if u.path == "/api/start":
            with LOCK:
                if STATE["running"]:
                    self._send_json({"ok": False, "error": "Sweep already running"}, 409)
                    return
                run_id = uuid.uuid4().hex[:8]
                rec = {
                    "run_id": run_id,
                    "tag": str(body.get("tag") or f"sweep_{run_id}"),
                    "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "finished_at": None,
                    "status": "running",
                    "config": body,
                    "cells": [],
                }
                STATE["runs"].append(rec)
                STATE["running"] = True
                STATE["stop_requested"] = False
                STATE["active_run_id"] = run_id
                STATE["current_status"] = f"Starting '{rec['tag']}'..."
                _save_history()
            t = threading.Thread(target=_worker_thread, args=(body, rec), daemon=True)
            t.start()
            self._send_json({"ok": True, "run_id": run_id})
            return

        if u.path == "/api/stop":
            with LOCK:
                STATE["stop_requested"] = True
                STATE["current_status"] = "Stopping after current active request(s)..."
            _log("Stop requested by user.")
            self._send_json({"ok": True})
            return

        if u.path == "/api/clear":
            with LOCK:
                if STATE["running"]:
                    self._send_json({"ok": False, "error": "Stop active sweep before wiping"}, 409)
                    return
                STATE["runs"] = []
                STATE["live_log"] = []
                STATE["progress_done"] = 0
                STATE["progress_total"] = 0
                _save_history()
            self._send_json({"ok": True})
            return

        self.send_error(404)


def main() -> None:
    _load_history()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"[grid_search_ui] Listening on http://127.0.0.1:{PORT}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
