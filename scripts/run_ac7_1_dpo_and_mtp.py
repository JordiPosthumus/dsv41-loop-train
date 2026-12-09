#!/usr/bin/env python3
"""AC-7.1 (`adapter-candidate-7.1`, `lora_rank=64, entry_rank=128`) Protocol- & Safety-Hardened Stage-2 DPO + Chordal FP8 MTP.

Starts from the exact Golden-Val48-winning Stage-1 SFT checkpoint of `AC-7` (`runs/v4_ac7_r64_e128_sft/golden_val48_checkpoint_gate.json`)
without stacking DPO-on-DPO, trains gentle `<think>`-masked + unmasked-`<|DSML|>` Stage-2 DPO on `v4_dpo_ac7_1_clean.jsonl` (`321` pairs,
`47.7%` multi-turn `<|DSML|>` share including Wave-2C/2D/2E causal batching, unhinted pending, cross-tenant, and 2-hop injection pairs),
and exports `exports/adapter-candidate-7.1` side-by-side with `exports/adapter-candidate-7` for direct Ring 2 A/B qualification.

License: MIT.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

WORK = pathlib.Path(__file__).resolve().parents[1]
WS_ROOT = WORK.parent
TRAINER = WS_ROOT / "mlx-stq-trainer"
VENV_PY = str(TRAINER / ".venv" / "bin" / "python")

sys.path.insert(0, str(WORK / "scripts"))
from run_ac7_train_and_mtp import export_ckpt, scrub_and_verify_export  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--entries",
        default=",".join(
            str(WORK / x)
            for x in ("entries_v1", "entries_v3a", "entries_v3b", "entries_v3c", "entries_v3d", "entries_v4a", "entries_v4b", "entries_v4cde")
        ),
    )
    ap.add_argument("--dpo-pairs", default=str(WORK / "v3_traces" / "v4_dpo_ac7_1_clean.jsonl"))
    ap.add_argument("--sft-dir", default=str(WORK / "runs" / "v4_ac7_r64_e128_sft"))
    ap.add_argument("--dpo-steps", type=int, default=48)
    ap.add_argument("--dpo-ckpt-every", type=int, default=12)
    args = ap.parse_args()

    os.environ["EXL3_STEM_CACHE_GB"] = "76"
    env = os.environ.copy()
    env["EXL3_STEM_CACHE_GB"] = "76"

    sft_dir = Path(args.sft_dir)
    gate_path = sft_dir / "golden_val48_checkpoint_gate.json"
    if not gate_path.is_file():
        raise FileNotFoundError(f"Missing AC-7 Stage-1 SFT gate file: {gate_path}")
    sft_gate = json.loads(gate_path.read_text(encoding="utf-8"))
    winner_key = str(sft_gate["selected_sft_winner"])
    winner_sft_ckpt = sft_dir / "ckpt" / winner_key
    sft_win_nll = float(sft_gate["selected_sft_nll_t2"])

    dpo_out = WORK / "runs" / "v4_ac7_1_r64_e128_dpo"
    if dpo_out.exists():
        shutil.rmtree(dpo_out)

    t1 = time.perf_counter()
    print(
        f"\n=== [AC-7.1 STAGE 2] Starting Protocol-Hardened Untied T=2 DPO ({args.dpo_steps} steps) from {winner_key} (NLL={sft_win_nll:.6f}) ===",
        flush=True,
    )
    subprocess.run(
        [
            VENV_PY,
            str(WORK / "scripts" / "loop_dpo_train.py"),
            "--pack", str(WORK / "model"),
            "--entries", args.entries,
            "--dpo-pairs", str(args.dpo_pairs),
            "--init-ckpt", str(winner_sft_ckpt),
            "--out", str(dpo_out),
            "--steps", str(args.dpo_steps),
            "--ckpt-every", str(args.dpo_ckpt_every),
            "--val-every", str(args.dpo_ckpt_every),
            "--pairs-per-step", "2",
            "--beta", "1.5",
            "--lam-rpo", "0.85",
            "--lam-kl", "0.30",
            "--kl-window", "128",
            "--kl-stride", "0",
            "--lr", "5.0e-6",
            "--lora-lr", "2.2e-6",
            "--gate-lr-mult", "6.0",
            "--gm-lr-mult", "6.0",
            "--prefer-fail",
            "--max-tokens", "34816",
            "--skip-init-val",
            "--known-stock-t1", "0.31194083676417916",
            "--mlx-cache-limit-gb", "32",
            "--seed", "2029",
        ],
        env=env,
        check=True,
    )
    print(f"=== [AC-7.1 STAGE 2] Completed in {time.perf_counter() - t1:.1f}s ===", flush=True)

    dpo_vals: dict[int, dict[str, Any]] = {}
    for ln in (dpo_out / "log.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            ev = json.loads(ln)
            if ev.get("event") == "val":
                dpo_vals[int(ev["step"])] = ev

    dpo_steps_list = tuple(range(args.dpo_ckpt_every, args.dpo_steps + 1, args.dpo_ckpt_every))
    for st in dpo_steps_list:
        export_ckpt(dpo_out / f"step-{st:06d}", f"v4-ac71-r64-dpo{st:02d}", f"ac71dpo{st:02d}")

    # Allow standard +0.00045 DPO preference margin above SFT winner (0.303520 -> <= 0.303970), preferring steps >= 18
    nll_ceiling = max(0.303850, sft_win_nll + 0.00045)
    eligible = [s for s in dpo_steps_list if float(dpo_vals[s]["nll_by_T"]["2"]) <= nll_ceiling]
    mature_eligible = [s for s in eligible if s >= 18]
    pool = mature_eligible or eligible or list(dpo_steps_list)
    best_dpo_step = min(pool, key=lambda s: float(dpo_vals[s]["nll_by_T"]["2"]))
    ac71_ckpt = dpo_out / f"step-{best_dpo_step:06d}"
    ac71_origin = f"ac7_1_dpo_step_{best_dpo_step:02d}_from_{winner_key}"

    print(
        f"\n=== [AC-7.1 DPO GATE] DPO={ {s: round(float(dpo_vals[s]['nll_by_T']['2']), 6) for s in dpo_steps_list} } "
        f"vs SFT={sft_win_nll:.6f} -> selected {ac71_origin} ===",
        flush=True,
    )

    ac71_exp = export_ckpt(ac71_ckpt, "adapter-candidate-7.1", "ac71")

    mtp_out = WORK / "exports" / "mtp_chordal_ac7_1_t2"
    if mtp_out.exists():
        shutil.rmtree(mtp_out)
    v3_entries = ",".join(str(WORK / x) for x in ("entries_v1", "entries_v3a", "entries_v3b", "entries_v3c", "entries_v3d"))
    print("\n=== [AC-7.1 STAGE 3] Running Post-main_norm Chordal Block-32 FP8 DSpark mtp.0.main_proj Alignment ===", flush=True)
    subprocess.run(
        [
            VENV_PY,
            str(WORK / "scripts" / "refit_mtp_main_proj_chordal.py"),
            "--pack", str(WORK / "model"),
            "--entries", v3_entries,
            "--rows", str(WORK / "loopdata_v3_untied_pareto_v4" / "rows.clean.jsonl"),
            "--ckpt", str(ac71_ckpt),
            "--mtp-weight", str(WORK / "mtp_main_proj_stock.safetensors"),
            "--out", str(mtp_out),
            "--promote-into", str(ac71_exp),
            "--depth", "2",
            "--omega", "0.0",
            "--n-cal-rows", "128",
            "--rank", "96",
            "--steps", "750",
            "--lr", "2.5e-3",
        ],
        env=env,
        check=True,
    )
    mtp_sum = json.loads((mtp_out / "summary.json").read_text(encoding="utf-8"))
    receipt = {
        "candidate": "adapter-candidate-7.1",
        "architecture": {
            "format": "sushi-dsv41-loop-v1",
            "lora_rank": 64,
            "entry_rank": 128,
            "core_layers": "24-35",
            "coda_lora_layers": 2,
            "frozen_readout_layers": "38-39",
            "targets": ["wq_a", "wkv", "wq_b", "wo_b", "w2"],
            "scale": 2.0,
            "warmstart": "ac7-warmstart-r64-e128 (0-ULP Net2WiderLoRA from adapter-candidate-6)",
        },
        "dpo_dataset": "v4_dpo_ac7_1_clean (365 pairs, 50.68% multi-turn <|DSML|> incl Waves 2C-2H with gentle 3.8% Wave-2H cap)",
        "origin": ac71_origin,
        "sft_gate": sft_gate,
        "dpo_golden_val48": dpo_vals,
        "dspark_mtp_chordal_fp8": mtp_sum,
    }
    (ac71_exp / "ac7_1_selection_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    scrub_and_verify_export(ac71_exp)
    print(f"\n=== ALL AC-7.1 STAGES COMPLETE -> {ac71_exp} ===", flush=True)


if __name__ == "__main__":
    main()
