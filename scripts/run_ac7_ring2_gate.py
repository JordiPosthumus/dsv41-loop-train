#!/usr/bin/env python3
"""Benchmark `adapter-candidate-7` (`AC-7-Fast`, `lora_rank=64, entry_rank=128`, `T=2, omega=0.0`) 100% SOLO on Drained Ring 2 (:18092).

Enforces zero contention (asserts Ring 2 `drained: true`, Ring 1 `drained: false`) before EVERY step:
  0. Sync 8-file `overlay_fast/` + `adapter-candidate-7` (incl. `mtp_main_proj_folded_fp8_t2.safetensors`) + fast profile
     across ALL THREE Ring 2 nodes (`.245`, `.252`, `.247`) -> Boot Ring 2 & verify `loop-fast` + `DSpark main_proj` logs.
  1. 6-Case Clean-Room `/v1/messages` Long-Context & Effort Anti-Repetition Gate (`eval_anthropic_messages_antirep.py`)
  2. `Agentic19` Native `<|DSML|>` (`c=16` SOLO)
  3. `GroundedFaith-64` (`GF-40` + `Hard-24`, Direct + Think, `c=16` SOLO)
  4. Held-Out 16-Task Multi-Turn `DSH + Hermes` (`c=16` SOLO)
  5. `LiveCodeBench v6` `hard20_disjoint` -> full `lcb53 @ 64k` (`c=16` SOLO) + constructive regrade
  6. `GPQA Diamond` (`198 x 4 = 792` samples, `temp=1.0, top_p=1.0, max_tokens=65536, effort=75`, `c=16` SOLO)

License: MIT.
"""
from __future__ import annotations

import json
import pathlib
import os
import subprocess
import sys
import time

WORK = pathlib.Path(__file__).resolve().parents[1]
WS_ROOT = WORK.parent
EVAL_REPO = WS_ROOT / "dsv41-loop-eval"
PROF_DIR = WS_ROOT / "dsv41-loop-port" / "profiles"
OVERLAY_FAST_DIR = WS_ROOT / "dsv41-loop-port" / "overlay_fast"
VENV_PY = str(WS_ROOT / "mlx-stq-trainer" / ".venv" / "bin" / "python")
SERVER = os.environ.get("SPARK_R2_SERVER", "http://127.0.0.1:18092")
R2_NODES = tuple(x.strip() for x in os.environ.get("SPARK_R2_NODES", "spark-1,spark-2,spark-3").split(",") if x.strip())
R2_HEAD = R2_NODES[0]
R2_CHECKOUT = os.environ.get("SPARK_REMOTE_CHECKOUT", "~/spark-c78")
DRAIN_MJS = os.environ.get("SPARK_DRAIN_MJS", "")
LABEL = "ac7_fast_d2_w000"

sys.path.insert(0, str(WORK / "scripts"))
from run_ac6_ring2_gate import regrade_lcb  # noqa: E402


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


def main() -> None:
    verify_ring2_drained()
    ac7_exp = WORK / "exports" / "adapter-candidate-7"
    prof_path = PROF_DIR / "site-c78-loop-ac7-fast-d2-w000.local.json"
    assert (ac7_exp / "model.safetensors").is_file(), f"Missing {ac7_exp / 'model.safetensors'}"
    assert (ac7_exp / "mtp_main_proj_folded_fp8_t2.safetensors").is_file(), "Missing folded FP8 MTP sidecar!"
    assert prof_path.is_file(), f"Missing profile {prof_path}"

    # 0. Sync overlay_fast + adapter-candidate-7 + profile to ALL 3 Ring 2 nodes
    for node in R2_NODES:
        run_step(f"Create directories on {node}", [
            "ssh", node, f"mkdir -p {R2_CHECKOUT}/cache/loop-overlay-fast {R2_CHECKOUT}/cache/loop-overlay/adapter-candidate-7 {R2_CHECKOUT}/config",
        ])
        run_step(f"Sync overlay_fast to {node}", [
            "rsync", "-az", "--delete", f"{OVERLAY_FAST_DIR}/", f"{node}:{R2_CHECKOUT}/cache/loop-overlay-fast/",
        ])
        run_step(f"Sync adapter-candidate-7 to {node}", [
            "rsync", "-az", "--delete", f"{ac7_exp}/", f"{node}:{R2_CHECKOUT}/cache/loop-overlay/adapter-candidate-7/",
        ])
        run_step(f"Sync AC-7-Fast profile to {node}", [
            "rsync", "-az", str(prof_path), f"{node}:{R2_CHECKOUT}/config/",
        ])

    run_step("Boot Ring 2 into AC-7-Fast (r=64, entry=128, T=2, omega=0.0, kv=2.50GiB)", [
        "ssh", R2_HEAD,
        "set -euo pipefail && "
        f"cd {R2_CHECKOUT} && export TMPDIR=/tmp && "
        "./bin/spark --cluster-config config/site-c78-loop-ac7-fast-d2-w000.local.json cluster start --replace --change-shape --apply && "
        "curl -sf http://127.0.0.1:8000/v1/models && "
        "docker logs spark-ds41f 2>&1 | grep -iE 'loop-fast|DSpark main_proj|bind_loop' | tail -n 20",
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

    # 5. LiveCodeBench v6 hard20_disjoint -> full lcb53 @ 64k + Constructive Regrade
    lcb_out = EVAL_REPO / "results" / f"lcb53_64k_{LABEL}"
    run_step("LiveCodeBench v6 hard20_disjoint @ 64k (c=16 SOLO)", [
        sys.executable, str(EVAL_REPO / "bench_data" / "lcb_eval.py"),
        "--server", SERVER,
        "--problems", str(EVAL_REPO / "bench_data" / "problems_lcb60_plus.jsonl"),
        "--ids", str(EVAL_REPO / "bench_data" / "hard20_disjoint.txt"),
        "--arm", LABEL, "--effort", "high", "--max-tokens", "65536", "--concurrency", "16",
        "--out", str(lcb_out),
    ])
    run_step("LiveCodeBench v6 remaining 33 items -> full lcb53 @ 64k (c=16 SOLO)", [
        sys.executable, str(EVAL_REPO / "bench_data" / "lcb_eval.py"),
        "--server", SERVER,
        "--problems", str(EVAL_REPO / "bench_data" / "problems_lcb60_plus.jsonl"),
        "--ids", str(EVAL_REPO / "bench_data" / "lcb53.txt"),
        "--arm", LABEL, "--effort", "high", "--max-tokens", "65536", "--concurrency", "16",
        "--out", str(lcb_out),
    ])
    regrade_lcb(lcb_out)

    # 6. GPQA Diamond (198 x 4 = 792 samples, c=16 SOLO)
    gpqa_out = EVAL_REPO / "results" / f"gpqa_diamond_{LABEL}"
    run_step("GPQA Diamond 4-Epoch 792-Sample Eval (c=16 SOLO)", [
        VENV_PY, str(WORK / "scripts" / "eval_gpqa_diamond_paired.py"),
        "--server", SERVER, "--arm", LABEL, "--epochs", "4", "--concurrency", "16", "--out", str(gpqa_out),
    ])

    print(f"\n=== ALL 6 SOLO RING-2 GATES COMPLETE FOR {LABEL} ===", flush=True)


if __name__ == "__main__":
    main()
