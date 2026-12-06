#!/usr/bin/env python3
"""Deploy `v3-concise-agentic-final` to drained Ring 2 (:18092) and run the full 4-benchmark suite 100% SOLO.

Sequential SOLO execution (zero co-scheduling contention on Ring 2):
  1. GroundedFaith-64 (GF-40 + Hard24, Direct + Think, c=16)
  2. Held-Out 16-Task Multi-Turn DSH + Hermes (effort=75, temp=0.0, c=16)
  3. Agentic19 Native `<|DSML|>` (effort=high, temp=0.0, c=16)
  4. LiveCodeBench v6 `lcb53 @ 64k` (effort=high, temp=1.0, c=16):
       4a. `hard20_disjoint.txt` first (20 hardest items -> immediate apples-to-apples vs 13-cell grid)
       4b. `lcb53.txt` into the same `--out` dir (completes remaining 33 items with 0 duplicate calls)
       4c. `regrade_lcb53_batched.py` constructive AtCoder regrade
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import json
import pathlib
import statistics
import subprocess
import sys
import time

WORK = pathlib.Path(str(_WS_ROOT / "dsv41-loop-train"))
EVAL_REPO = pathlib.Path(str(_WS_ROOT / "dsv41-loop-eval"))
PROF_DIR = pathlib.Path(str(_WS_ROOT / "dsv41-loop-port/profiles"))
VENV_PY = str(_WS_ROOT / "mlx-stq-trainer/.venv/bin/python")
SERVER = "http://127.0.0.1:18092"
R2_HEAD = _os.environ.get("RING2_HEAD_SSH", "user@ring2-head")
DRAIN_MJS = _os.environ.get("STARGATE_DRAIN_SCRIPT", "stargate_drain.mjs")

LABEL = "v3concise_final_d2_w000"


def verify_ring2_drained() -> None:
    proc = subprocess.run(["node", DRAIN_MJS, "status"], capture_output=True, text=True, check=True)
    workers = json.loads(proc.stdout)
    r1 = next((w for w in workers if w["id"] == "ds41f-ring"), None)
    r2 = next((w for w in workers if w["id"] == "ds41f-ring2"), None)
    if not r1 or r1.get("drained"):
        raise RuntimeError(f"Refusing eval: Ring 1 (ds41f-ring) must remain active in StarGate: {r1}")
    if not r2 or not r2.get("drained"):
        raise RuntimeError(f"Refusing eval: Ring 2 (ds41f-ring2) must be drained: {r2}")


def run_step(desc: str, cmd: list[str]) -> float:
    verify_ring2_drained()
    t0 = time.perf_counter()
    print(f"\n=== [{time.strftime('%H:%M:%S')}] START: {desc} ===", flush=True)
    subprocess.run(cmd, check=True)
    dt = round(time.perf_counter() - t0, 1)
    print(f"=== [{time.strftime('%H:%M:%S')}] DONE: {desc} in {dt}s ===", flush=True)
    return dt


def main() -> None:
    verify_ring2_drained()

    # 0. Stage export + profiles to Ring 2 & boot T=2, omega=0.0
    exp_dir = WORK / "exports" / "v3-concise-agentic-final"
    profs = [
        str(PROF_DIR / "site-c78-loop-v3concise-final-d2-w000.local.json"),
        str(PROF_DIR / "site-c78-loop-v3concise-final-d2-w015.local.json"),
        str(PROF_DIR / "site-c78-loop-v3concise-final-d3-w030.local.json"),
    ]
    run_step("Stage v3-concise-agentic-final to Ring 2 head", [
        "rsync", "-az", f"{exp_dir}/", f"{R2_HEAD}:{_os.environ.get('SPARK_REMOTE_ROOT', '/opt/spark-c78')}/cache/loop-overlay/v3-concise-agentic-final/",
    ])
    run_step("Stage final profiles to Ring 2 head", [
        "rsync", "-az", *profs, f"{R2_HEAD}:{_os.environ.get('SPARK_REMOTE_ROOT', '/opt/spark-c78')}/config/",
    ])
    run_step("Boot Ring 2 into v3-concise-agentic-final (T=2, omega=0.0)", [
        "ssh", R2_HEAD, "bash", "/tmp/boot_ring2_v3clean200.sh",
        "config/site-c78-loop-v3concise-final-d2-w000.local.json",
    ])

    # 1. GroundedFaith-64 (GF-40 + Hard24)
    run_step("GroundedFaith-40 (Direct + Think, c=16)", [
        sys.executable, str(WORK / "scripts" / "eval_grounded_faith40.py"),
        "--server", SERVER, "--label", LABEL, "--mode", "both", "--concurrency", "16",
    ])
    run_step("GroundedFaith-Hard24 (Direct + Think, c=16)", [
        sys.executable, str(WORK / "scripts" / "eval_grounded_faith_hard24.py"),
        "--server", SERVER, "--label", LABEL, "--mode", "both", "--concurrency", "16",
    ])

    # 2. Held-Out 16-Task Multi-Turn DSH + Hermes (100% SOLO!)
    run_step("DSH + Hermes 16-Task Held-Out Benchmark (c=16 SOLO)", [
        VENV_PY, str(WORK / "v3_generators" / "gen_dsh_hermes_agents.py"),
        "--eval", "--arm", LABEL, "--url", f"{SERVER}/v1", "--eval-temp", "0.0", "--concurrency", "16",
    ])

    # 3. Agentic19 Native <|DSML|> (100% SOLO!)
    a19_out = EVAL_REPO / "results" / "agentic19_native" / LABEL
    run_step("Agentic19 Native <|DSML|> (c=16 SOLO)", [
        sys.executable, str(WORK / "scripts" / "eval_agentic19_native_dsml.py"),
        "--server", SERVER, "--arm", LABEL, "--concurrency", "16", "--out", str(a19_out),
    ])

    # 4a. LiveCodeBench v6 hard20_disjoint @ 64k FIRST (into unified lcb53 out dir!)
    lcb_out = EVAL_REPO / "results" / f"lcb53_64k_{LABEL}"
    run_step("LiveCodeBench v6 hard20_disjoint @ 64k (20 hardest items first, c=16 SOLO)", [
        sys.executable, str(EVAL_REPO / "bench_data" / "lcb_eval.py"),
        "--server", SERVER,
        "--problems", str(EVAL_REPO / "bench_data" / "problems_lcb60_plus.jsonl"),
        "--ids", str(EVAL_REPO / "bench_data" / "hard20_disjoint.txt"),
        "--arm", LABEL,
        "--effort", "high",
        "--max-tokens", "65536",
        "--concurrency", "16",
        "--out", str(lcb_out),
    ])
    # Snapshot hard20_disjoint summary immediately
    h20_rows = [json.loads(l) for l in (lcb_out / "results.jsonl").read_text().splitlines() if l.strip()]
    h20_toks = [int(r.get("completion_tokens") or 0) for r in h20_rows]
    (lcb_out / "hard20_snapshot.json").write_text(json.dumps({
        "n": len(h20_rows),
        "pass_64k": sum(1 for r in h20_rows if r["passed"]),
        "pass_32k": sum(1 for r in h20_rows if r["passed"] and int(r.get("completion_tokens") or 0) <= 32768),
        "cap_hits": sum(1 for r in h20_rows if r.get("cap_hit")),
        "mean_tokens": round(statistics.mean(h20_toks), 1) if h20_toks else 0,
        "median_tokens": round(statistics.median(h20_toks), 1) if h20_toks else 0,
    }, indent=2) + "\n")

    # 4b. Complete remaining 33 items of lcb53 @ 64k into same out dir!
    run_step("LiveCodeBench v6 remaining 33 items -> full lcb53 @ 64k (c=16 SOLO)", [
        sys.executable, str(EVAL_REPO / "bench_data" / "lcb_eval.py"),
        "--server", SERVER,
        "--problems", str(EVAL_REPO / "bench_data" / "problems_lcb60_plus.jsonl"),
        "--ids", str(EVAL_REPO / "bench_data" / "lcb53.txt"),
        "--arm", LABEL,
        "--effort", "high",
        "--max-tokens", "65536",
        "--concurrency", "16",
        "--out", str(lcb_out),
    ])
    print("\n=== ALL 4 SOLO LIVE BENCHMARKS COMPLETE FOR", LABEL, "===", flush=True)


if __name__ == "__main__":
    main()
