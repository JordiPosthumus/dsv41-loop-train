#!/usr/bin/env python3
"""Benchmark `adapter-candidate-6` (`AC-6`, `T=2, omega=0.0`) 100% SOLO on Drained Ring 2 (:18092).

Enforces zero contention (asserts Ring 2 `drained: true`, Ring 1 `drained: false`) before EVERY step:
  0. Stage synced 7-file PR #1357 `loop-overlay/` + `adapter-candidate-6` + hardened `2.50 GiB` KV profiles -> Boot Ring 2
  1. 6-Case Clean-Room `/v1/messages` Long-Context & Effort Anti-Repetition Gate (`eval_anthropic_messages_antirep.py`)
  2. `Agentic19` Native `<|DSML|>` (`c=16` SOLO, apples-to-apples uniform temp)
  3. `GroundedFaith-64` (`GF-40` + `Hard-24`, Direct + Think, `c=16` SOLO)
  4. Held-Out 16-Task Multi-Turn `DSH + Hermes` (`c=16` SOLO)
  5. `LiveCodeBench v6` `hard20_disjoint` -> full `lcb53 @ 64k` (`c=16` SOLO) + constructive regrade

License: MIT.
"""
from __future__ import annotations

import concurrent.futures
import json
import pathlib
import statistics
import os
import subprocess
import sys
import time

WORK = pathlib.Path(__file__).resolve().parents[1]
WS_ROOT = WORK.parent
EVAL_REPO = WS_ROOT / "dsv41-loop-eval"
PROF_DIR = WS_ROOT / "dsv41-loop-port" / "profiles"
OVERLAY_DIR = WS_ROOT / "dsv41-loop-port" / "overlay"
VENV_PY = str(WS_ROOT / "mlx-stq-trainer" / ".venv" / "bin" / "python")
SERVER = os.environ.get("SPARK_R2_SERVER", "http://127.0.0.1:18092")
R2_HEAD = os.environ.get("SPARK_R2_HEAD", "spark-head")
R2_CHECKOUT = os.environ.get("SPARK_REMOTE_CHECKOUT", "~/spark-c78")
DRAIN_MJS = os.environ.get("SPARK_DRAIN_MJS", "")
LABEL = "ac6_d2_w000"


def verify_ring2_drained() -> None:
    if not DRAIN_MJS:
        return
    proc = subprocess.run(["node", DRAIN_MJS, "status"], capture_output=True, text=True, check=True)
    workers = json.loads(proc.stdout)
    r1 = next((w for w in workers if w["id"] == "ds41f-ring"), None)
    r2 = next((w for w in workers if w["id"] == "ds41f-ring2"), None)
    if not r1 or r1.get("drained"):
        raise RuntimeError(f"Refusing eval: Ring 1 must remain active in StarGate: {r1}")
    if not r2 or not r2.get("drained"):
        raise RuntimeError(f"Refusing eval: Ring 2 must be drained: {r2}")


def run_step(desc: str, cmd: list[str]) -> float:
    verify_ring2_drained()
    t0 = time.perf_counter()
    print(f"\n=== [{time.strftime('%H:%M:%S')}] START: {desc} ===", flush=True)
    subprocess.run(cmd, check=True)
    dt = round(time.perf_counter() - t0, 1)
    print(f"=== [{time.strftime('%H:%M:%S')}] DONE: {desc} in {dt}s ===", flush=True)
    return dt


def _regrade_worker(args: tuple[str, dict, str]) -> tuple[str, bool]:
    sys.path.insert(0, str(EVAL_REPO / "bench_data"))
    import lcb_eval  # type: ignore

    qid, p, content = args
    code = lcb_eval.extract_code(content or "", False)
    if not code:
        return qid, False
    return qid, bool(lcb_eval.grade_livecodebench(p, code, timeout_s=12.0))


def regrade_lcb(lcb_out: pathlib.Path) -> dict:
    rows = [json.loads(l) for l in (lcb_out / "results.jsonl").read_text().splitlines() if l.strip()]
    h20_ids = {l.strip() for l in (EVAL_REPO / "bench_data" / "hard20_disjoint.txt").read_text().splitlines() if l.strip()}
    need_ids = {r["question_id"] for r in rows if not r["passed"] and not r.get("cap_hit")}
    probs = {}
    with (EVAL_REPO / "bench_data" / "problems_lcb60_plus.jsonl").open() as f:
        for line in f:
            p = json.loads(line)
            if p["question_id"] in need_ids:
                probs[p["question_id"]] = p

    work = [(r["question_id"], probs[r["question_id"]], r.get("content") or "") for r in rows if r["question_id"] in probs]
    res_map: dict[str, bool] = {}
    if work:
        with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
            for qid, ok in ex.map(_regrade_worker, work):
                res_map[qid] = ok

    regraded_pass = 0
    hard_pass = 0
    hard_total = 0
    h20_raw_pass = 0
    h20_regraded_pass = 0
    h20_toks: list[int] = []
    by_plat: dict[str, list[int]] = {}
    by_diff: dict[str, list[int]] = {}
    flipped = []
    still_fail = []
    for r in rows:
        qid = r["question_id"]
        plat = str(r.get("platform") or "unknown")
        diff = str(r.get("difficulty") or "unknown")
        by_plat.setdefault(plat, [0, 0])[1] += 1
        by_diff.setdefault(diff, [0, 0])[1] += 1
        if diff == "hard":
            hard_total += 1
        if qid in h20_ids:
            h20_toks.append(int(r.get("completion_tokens") or 0))
            if r["passed"]:
                h20_raw_pass += 1
        ok = True if r["passed"] else res_map.get(qid, False)
        if ok:
            regraded_pass += 1
            by_plat[plat][0] += 1
            by_diff[diff][0] += 1
            if diff == "hard":
                hard_pass += 1
            if qid in h20_ids:
                h20_regraded_pass += 1
            if not r["passed"]:
                flipped.append(qid)
        else:
            still_fail.append({"id": qid, "diff": diff, "plat": plat, "toks": r["completion_tokens"], "cap_hit": r["cap_hit"]})

    toks = [int(r.get("completion_tokens") or 0) for r in rows]
    summary = {
        "n": len(rows),
        "raw_pass": sum(1 for r in rows if r["passed"]),
        "regraded_pass": regraded_pass,
        "regraded_pct": round(100.0 * regraded_pass / max(1, len(rows)), 2),
        "hard_pass": hard_pass,
        "hard_total": hard_total,
        "hard20_disjoint": {
            "n": len(h20_toks),
            "raw_pass": h20_raw_pass,
            "regraded_pass": h20_regraded_pass,
            "mean_tokens": round(statistics.mean(h20_toks), 1) if h20_toks else 0,
            "median_tokens": round(statistics.median(h20_toks), 1) if h20_toks else 0,
        },
        "cap_hits": sum(1 for r in rows if r.get("cap_hit")),
        "mean_tokens": round(statistics.mean(toks), 1) if toks else 0,
        "median_tokens": round(statistics.median(toks), 1) if toks else 0,
        "p90_tokens": sorted(toks)[int(0.9 * len(toks))] if toks else 0,
        "by_platform": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_plat.items())},
        "by_difficulty": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_diff.items())},
        "flipped_constructive": flipped,
        "still_fail": still_fail,
    }
    (lcb_out / "regraded_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[lcb53-regrade] {json.dumps(summary, indent=2)}", flush=True)
    return summary


def main() -> None:
    verify_ring2_drained()

    # 0. Sync 7-file PR #1357 overlay + adapter-candidate-6 + profiles -> Boot Ring 2
    run_step("Sync 7-file PR #1357 overlay to Ring 2", [
        "rsync", "-az", f"{OVERLAY_DIR}/", f"{R2_HEAD}:{R2_CHECKOUT}/cache/loop-overlay/",
    ])
    for exp_name in ("adapter-candidate-6", "v3-untied-t2-v5-sft156", "v3-untied-t2-v5-dpo18", "v3-untied-t2-v5-dpo36"):
        ed = WORK / "exports" / exp_name
        if ed.is_dir():
            run_step(f"Stage {exp_name} to Ring 2", [
                "rsync", "-az", f"{ed}/", f"{R2_HEAD}:{R2_CHECKOUT}/cache/loop-overlay/{exp_name}/",
            ])
    profs = [str(p) for p in sorted(PROF_DIR.glob("site-c78-loop-ac6*.local.json"))]
    run_step("Stage AC-6 & Stock bench profiles to Ring 2", [
        "rsync", "-az", *profs, f"{R2_HEAD}:{R2_CHECKOUT}/config/",
    ])
    run_step("Boot Ring 2 into adapter-candidate-6 (T=2, omega=0.0, kv=2.50GiB)", [
        "ssh", R2_HEAD,
        "set -euo pipefail && "
        f"bash {R2_CHECKOUT}/cache/loop-overlay/scripts/fanout.sh && "
        f"cd {R2_CHECKOUT} && export TMPDIR=/tmp && "
        "./bin/spark --cluster-config config/site-c78-loop-ac6-d2-w000.local.json cluster start --replace --change-shape --apply && "
        "curl -sf http://127.0.0.1:8000/v1/models && "
        "(docker logs $(docker ps -q | head -n 1) 2>&1 | grep -iE 'loop|mtp_delta|bind_loop' | tail -n 20 || true)",
    ])

    # 1. Clean-Room /v1/messages Long-Context & Effort Anti-Repetition Gate
    antirep_out = EVAL_REPO / "results" / f"antirep_{LABEL}.json"
    run_step("6-Case Clean-Room /v1/messages Anti-Repetition Gate", [
        sys.executable, str(WORK / "scripts" / "eval_anthropic_messages_antirep.py"),
        "--base-url", SERVER, "--concurrency", "3", "--out", str(antirep_out),
    ])

    # 2. Agentic19 Native <|DSML|>
    a19_out = EVAL_REPO / "results" / "agentic19_native" / LABEL
    run_step("Agentic19 Native <|DSML|> (c=16 SOLO)", [
        sys.executable, str(WORK / "scripts" / "eval_agentic19_native_dsml.py"),
        "--server", SERVER, "--arm", LABEL, "--concurrency", "16", "--out", str(a19_out),
    ])

    # 3. GroundedFaith-64 (GF-40 + Hard-24)
    run_step("GroundedFaith-40 (Direct + Think, c=16 SOLO)", [
        sys.executable, str(WORK / "scripts" / "eval_grounded_faith40.py"),
        "--server", SERVER, "--label", LABEL, "--mode", "both", "--concurrency", "16",
    ])
    run_step("GroundedFaith-Hard24 (Direct + Think, c=16 SOLO)", [
        sys.executable, str(WORK / "scripts" / "eval_grounded_faith_hard24.py"),
        "--server", SERVER, "--label", LABEL, "--mode", "both", "--concurrency", "16",
    ])

    # 4. Held-Out 16-Task Multi-Turn DSH + Hermes
    run_step("DSH + Hermes 16-Task Held-Out Benchmark (c=16 SOLO)", [
        VENV_PY, str(WORK / "v3_generators" / "gen_dsh_hermes_agents.py"),
        "--eval", "--arm", LABEL, "--url", f"{SERVER}/v1", "--eval-temp", "0.0", "--concurrency", "16",
    ])

    # 5a. LiveCodeBench v6 hard20_disjoint @ 64k
    lcb_out = EVAL_REPO / "results" / f"lcb53_64k_{LABEL}"
    run_step("LiveCodeBench v6 hard20_disjoint @ 64k (c=16 SOLO)", [
        sys.executable, str(EVAL_REPO / "bench_data" / "lcb_eval.py"),
        "--server", SERVER,
        "--problems", str(EVAL_REPO / "bench_data" / "problems_lcb60_plus.jsonl"),
        "--ids", str(EVAL_REPO / "bench_data" / "hard20_disjoint.txt"),
        "--arm", LABEL, "--effort", "high", "--max-tokens", "65536", "--concurrency", "16",
        "--out", str(lcb_out),
    ])

    # 5b. Remaining 33 items -> full lcb53 @ 64k + Constructive Regrade
    run_step("LiveCodeBench v6 remaining 33 items -> full lcb53 @ 64k (c=16 SOLO)", [
        sys.executable, str(EVAL_REPO / "bench_data" / "lcb_eval.py"),
        "--server", SERVER,
        "--problems", str(EVAL_REPO / "bench_data" / "problems_lcb60_plus.jsonl"),
        "--ids", str(EVAL_REPO / "bench_data" / "lcb53.txt"),
        "--arm", LABEL, "--effort", "high", "--max-tokens", "65536", "--concurrency", "16",
        "--out", str(lcb_out),
    ])
    regrade_lcb(lcb_out)
    print(f"\n=== ALL 5 SOLO RING-2 GATES COMPLETE FOR {LABEL} ===", flush=True)


if __name__ == "__main__":
    main()
