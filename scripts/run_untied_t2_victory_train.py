#!/usr/bin/env python3
"""Run locked-in Swarm Untied T=2 Training Pipeline (`Stage-1B' T=2 SFT -> Stage-2B' T=2 DPO -> Sushi Exports + Profiles`) on 512 GiB M3 Ultra."""
from __future__ import annotations
import pathlib as _pathlib

_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

WORK = _REPO_ROOT
TRAINER = _WS_ROOT / "mlx-stq-trainer"
VENV_PY = str(TRAINER / ".venv" / "bin" / "python")
PROF_DIR = _WS_ROOT / "dsv41-loop-port" / "profiles"
ENTRIES = ",".join(str(WORK / x) for x in ("entries_v1", "entries_v3a", "entries_v3b", "entries_v3c", "entries_v3d"))


def scrub_export(exp_dir: Path) -> None:
    home_str = str(Path.home())
    for jf in exp_dir.rglob("*.json"):
        txt = jf.read_text(encoding="utf-8")
        txt = txt.replace(str(WORK) + "/", "").replace(str(_WS_ROOT) + "/", "").replace(home_str, "~")
        jf.write_text(txt, encoding="utf-8")
        assert home_str not in txt, f"Path leak in {jf}"


def export_ckpt(ckpt_dir: Path, exp_name: str, prof_tag: str) -> Path:
    exp_dir = WORK / "exports" / exp_name
    if exp_dir.exists():
        shutil.rmtree(exp_dir)
    subprocess.run(
        [VENV_PY, str(TRAINER / "tools" / "loop_export_sushi.py"), str(ckpt_dir), "--out", str(exp_dir)],
        check=True,
    )
    scrub_export(exp_dir)
    if PROF_DIR.is_dir():
        r2_base = json.loads((PROF_DIR / "site-c78-loop-v3clean200-d2-w000.local.json").read_text())
        r1_base = json.loads((PROF_DIR / "site-c78-ring1-loop-v3clean200-d2-w000.local.json").read_text())
        for fname, base, depth, omega, ref in [
            (f"site-c78-loop-{prof_tag}-d2-w000.local.json", r2_base, "2", "0.0", "prev"),
            (f"site-c78-loop-{prof_tag}-d2-w010.local.json", r2_base, "2", "0.10", "first"),
            (f"site-c78-ring1-loop-{prof_tag}-d2-w000.local.json", r1_base, "2", "0.0", "prev"),
        ]:
            doc = json.loads(json.dumps(base))
            env = doc["set"]["environment"]
            env["VLLM_DS41_LOOP_DIR"] = f"/cache/loop-overlay/{exp_name}"
            env["VLLM_DS41_LOOP_DEPTH"] = depth
            env["VLLM_DS41_LOOP_CD_OMEGA"] = omega
            env["VLLM_DS41_LOOP_CD_REF"] = ref
            doc["notes"] = f"candidate-78 + {exp_name} T={depth} omega={omega}"
            (PROF_DIR / fname).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"[export] Ready & scrubbed -> {exp_dir}", flush=True)
    return exp_dir


def main() -> None:
    env = os.environ.copy()
    env["EXL3_STEM_CACHE_GB"] = "68"
    env["EXL3_TRAIN_CACHE_GB"] = "68"

    sft_out = WORK / "runs" / "v3_untied_t2_sft_v4"
    ws_ckpt = str(WORK / "runs" / "v3_agentic_clean_v1" / "ckpt" / "step-000300")
    rows_v4 = str(WORK / "loopdata_v3_untied_pareto_v4" / "rows.clean.jsonl")

    # 1. Stage-1B' Untied T=2 SFT (32 steps, first 14 frozen LoRA for pure loop_gain_T2 amplification)
    t0 = time.perf_counter()
    print("\n=== [STAGE 1B'] Starting Untied T=2 SFT (32 steps, --max-train-passes 2, min_gs=0.0) ===", flush=True)
    subprocess.run(
        [
            VENV_PY,
            str(TRAINER / "tools" / "loop_sft_train.py"),
            "--pack", str(WORK / "model"),
            "--entries", ENTRIES,
            "--rows", rows_v4,
            "--out", str(sft_out),
            "--core", "24-35",
            "--max-train-passes", "2",
            "--ret-frac", "0.15",
            "--steps", "32",
            "--freeze-lora-steps", "14",
            "--ckpt-every", "16",
            "--rows-per-step", "4",
            "--rows-per-pass", "2",
            "--pass-tokens", "16384",
            "--lr", "1.6e-4",
            "--gate-lr-mult", "12.0",
            "--gm-lr-mult", "12.0",
            "--lora-lr", "1.0e-5",
            "--warmup-frac", "0.12",
            "--min-lr-ratio", "0.15",
            "--lam-kl", "0.12",
            "--kl-window", "128",
            "--kl-stride", "0",
            "--anchor-dropout", "0.0",
            "--cot-elision-prob", "0.0",
            "--prog-margin-w", "0.10",
            "--prog-margin-d1", "0.02",
            "--surprisal-alpha", "0.0",
            "--lam-stop", "0.0",
            "--stop-ce-mask-below", "0",
            "--lora-rank", "32",
            "--entry-rank", "64",
            "--coda-lora-layers", "2",
            "--targets", "wq_a,wkv,wq_b,wo_b,w2",
            "--indep-cursors",
            "--scale", "2.0",
            "--seed", "2026",
            "--warmstart-loop", ws_ckpt,
            "--warmstart-entry", ws_ckpt,
            "--warmstart-entry-min-gs", "0.0",
            "--b-init-scale", "0.0",
            "--val-rows", "48",
            "--val-every", "999",
            "--probe-val-every", "0",
            "--skip-init-val",
            "--mlx-cache-limit-gb", "32",
            "--no-power-check",
        ],
        env=env,
        check=True,
    )
    print(f"=== [STAGE 1B'] Completed in {time.perf_counter() - t0:.1f}s ===", flush=True)
    c1_ckpt = sft_out / "ckpt" / "step-000032"
    export_ckpt(c1_ckpt, "v3-untied-t2-sft-step32", "v3untied-sft32")

    # 2. Stage-2B' Untied T=2 Monotonic DPO (14 steps, think_spans-masked multi-turn, beta=1.6, lam_rpo=0.65)
    dpo_out = WORK / "runs" / "v3_untied_t2_dpo_v4"
    dpo_pairs = str(WORK / "v3_traces" / "v3_dpo_untied_pareto_v4.jsonl")
    t1 = time.perf_counter()
    print("\n=== [STAGE 2B'] Starting Untied T=2 DPO (14 steps, beta=1.6, lam_rpo=0.65, no --low-mem) ===", flush=True)
    subprocess.run(
        [
            VENV_PY,
            str(WORK / "scripts" / "loop_dpo_train.py"),
            "--pack", str(WORK / "model"),
            "--entries", ENTRIES,
            "--dpo-pairs", dpo_pairs,
            "--init-ckpt", str(c1_ckpt),
            "--out", str(dpo_out),
            "--steps", "14",
            "--ckpt-every", "7",
            "--pairs-per-step", "2",
            "--beta", "1.6",
            "--lam-rpo", "0.65",
            "--lam-kl", "0.25",
            "--kl-window", "128",
            "--kl-stride", "0",
            "--lr", "1.2e-5",
            "--lora-lr", "5e-6",
            "--gate-lr-mult", "15.0",
            "--gm-lr-mult", "15.0",
            "--prefer-fail",
            "--skip-init-val",
            "--val-every", "0",
            "--mlx-cache-limit-gb", "32",
            "--seed", "2026",
        ],
        env=env,
        check=True,
    )
    print(f"=== [STAGE 2B'] Completed in {time.perf_counter() - t1:.1f}s ===", flush=True)
    export_ckpt(dpo_out / "step-000007", "v3-untied-t2-dpo-step07", "v3untied-dpo07")
    export_ckpt(dpo_out / "step-000014", "v3-untied-t2-dpo-final", "v3untied-final")
    print("\n=== ALL UNTIED T=2 SFT + DPO STAGES & EXPORTS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
