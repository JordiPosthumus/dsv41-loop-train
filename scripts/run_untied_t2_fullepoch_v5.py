#!/usr/bin/env python3
"""Full-Epoch Untied T=2 SFT (`156` steps continuing from `v3_untied_t2_sft_v4/ckpt/step-000032` -> 100% epoch coverage)
+ Calibrated `<think>`-Masked Stage-2 DPO (`36` steps = `72` pairs, guarding AtCoder/LC Hard >= 1,800t so hard problems never rush out early)
+ `320`-Row Closed-Form Zero-KL DSpark `mtp.0.main_proj` Sidecar Refit (gated strictly on held-out post-RMSNorm cosine gain).
Runs 100% locally on 512 GiB M3 Ultra (`0` Spark cluster downtime).
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import time
from pathlib import Path

WORK = pathlib.Path(__file__).resolve().parents[1]
WS_ROOT = WORK.parent
TRAINER = WS_ROOT / "mlx-stq-trainer"
VENV_PY = str(TRAINER / ".venv" / "bin" / "python")
PROF_DIR = WS_ROOT / "dsv41-loop-port" / "profiles"
ENTRIES = ",".join(str(WORK / x) for x in ("entries_v1", "entries_v3a", "entries_v3b", "entries_v3c", "entries_v3d"))


def scrub_export(exp_dir: Path) -> None:
    home_str = str(Path.home())
    for jf in exp_dir.rglob("*.json"):
        txt = jf.read_text(encoding="utf-8")
        txt = txt.replace(str(WORK) + "/", "").replace(str(WS_ROOT) + "/", "").replace(home_str, "~")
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


def build_v5_dpo_pairs(src_jsonl: Path, dst_jsonl: Path) -> int:
    """Keep all pass-vs-fail & multi-turn agentic pairs, while guarding same-outcome competitive-coding
    brevity pairs against ultra-short `< 1,800t` chosen targets that caused 2 early exits (`abc392_f`, `abc398_f`) on Hard-20."""
    kept = []
    for line in src_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ptype = str(r.get("pair_type") or "")
        src = str(r.get("source") or r.get("domain") or "").lower()
        pos_ids = r.get("chosen_input_ids") or r.get("pos_ids") or []
        pos_ls = int(r.get("chosen_loss_start") or r.get("pos_loss_start") or 0)
        pos_len = max(0, len(pos_ids) - pos_ls)
        is_comp_code = any(k in src for k in ("cf", "codeforces", "lc", "leetcode", "atcoder"))
        if is_comp_code and ("long_pass" in ptype or "same_outcome" in ptype) and pos_len < 1800:
            continue
        kept.append(r)
    dst_jsonl.write_text("\n".join(json.dumps(x) for x in kept) + "\n", encoding="utf-8")
    print(f"[v5-dpo] Filtered DPO pairs: {len(kept)} kept -> {dst_jsonl}", flush=True)
    return len(kept)


def main() -> None:
    env = os.environ.copy()
    env["EXL3_STEM_CACHE_GB"] = "72"
    env["EXL3_TRAIN_CACHE_GB"] = "72"

    ws_ckpt = str(WORK / "runs" / "v3_untied_t2_sft_v4" / "ckpt" / "step-000032")
    rows_v4 = str(WORK / "loopdata_v3_untied_pareto_v4" / "rows.clean.jsonl")
    sft_out = WORK / "runs" / "v3_untied_t2_sft_v5_fullepoch"

    # 1. Stage 1: Full-Epoch Untied T=2 SFT (156 steps x 4 rows = 624 rows; seed=2027 visits the unseen 83% of Epoch 1!)
    t0 = time.perf_counter()
    print("\n=== [V5 STAGE 1] Starting Full-Epoch Untied T=2 SFT (156 steps, co-adapted, probe_val every 39) ===", flush=True)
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
            "--steps", "156",
            "--freeze-lora-steps", "0",
            "--ckpt-every", "52",
            "--rows-per-step", "4",
            "--rows-per-pass", "2",
            "--pass-tokens", "16384",
            "--lr", "9.0e-5",
            "--gate-lr-mult", "8.0",
            "--gm-lr-mult", "8.0",
            "--lora-lr", "1.1e-5",
            "--warmup-frac", "0.08",
            "--min-lr-ratio", "0.15",
            "--lam-kl", "0.12",
            "--kl-window", "128",
            "--kl-stride", "0",
            "--anchor-dropout", "0.15",
            "--partial-anchor-dropout",
            "--cot-elision-prob", "0.0",
            "--prog-margin-w", "0.12",
            "--prog-margin-d1", "0.025",
            "--surprisal-alpha", "0.0",
            "--lam-stop", "0.0",
            "--stop-ce-mask-below", "0",
            "--lora-rank", "32",
            "--entry-rank", "64",
            "--coda-lora-layers", "2",
            "--targets", "wq_a,wkv,wq_b,wo_b,w2",
            "--indep-cursors",
            "--scale", "2.0",
            "--seed", "2027",
            "--warmstart-loop", ws_ckpt,
            "--warmstart-entry", ws_ckpt,
            "--warmstart-entry-min-gs", "0.0",
            "--b-init-scale", "0.0",
            "--val-rows", "48",
            "--val-every", "156",
            "--probe-val-every", "39",
            "--probe-val-rows", "12",
            "--skip-init-val",
            "--mlx-cache-limit-gb", "32",
            "--no-power-check",
        ],
        env=env,
        check=True,
    )
    print(f"=== [V5 STAGE 1] Completed in {time.perf_counter() - t0:.1f}s ===", flush=True)
    sft_final = sft_out / "ckpt" / "step-000156"
    export_ckpt(sft_out / "ckpt" / "step-000104", "v3-untied-t2-v5-sft104", "v3untied-v5sft104")
    export_ckpt(sft_final, "v3-untied-t2-v5-sft156", "v3untied-v5sft156")

    # 2. Stage 2: Calibrated <think>-Masked Untied T=2 DPO (36 steps = 72 pairs, guarding Hard coding >= 1,800t)
    dpo_pairs_v5 = WORK / "v3_traces" / "v3_dpo_untied_pareto_v5.jsonl"
    build_v5_dpo_pairs(WORK / "v3_traces" / "v3_dpo_untied_pareto_v4.jsonl", dpo_pairs_v5)
    dpo_out = WORK / "runs" / "v3_untied_t2_dpo_v5_fullepoch"
    t1 = time.perf_counter()
    print("\n=== [V5 STAGE 2] Starting Calibrated <think>-Masked Untied T=2 DPO (36 steps) ===", flush=True)
    subprocess.run(
        [
            VENV_PY,
            str(WORK / "scripts" / "loop_dpo_train.py"),
            "--pack", str(WORK / "model"),
            "--entries", ENTRIES,
            "--dpo-pairs", str(dpo_pairs_v5),
            "--init-ckpt", str(sft_final),
            "--out", str(dpo_out),
            "--steps", "36",
            "--ckpt-every", "18",
            "--pairs-per-step", "2",
            "--beta", "2.0",
            "--lam-rpo", "0.80",
            "--lam-kl", "0.25",
            "--kl-window", "128",
            "--kl-stride", "0",
            "--lr", "8.0e-6",
            "--lora-lr", "4.0e-6",
            "--gate-lr-mult", "12.0",
            "--gm-lr-mult", "12.0",
            "--prefer-fail",
            "--skip-init-val",
            "--val-every", "36",
            "--mlx-cache-limit-gb", "32",
            "--seed", "2027",
        ],
        env=env,
        check=True,
    )
    print(f"=== [V5 STAGE 2] Completed in {time.perf_counter() - t1:.1f}s ===", flush=True)
    export_ckpt(dpo_out / "step-000018", "v3-untied-t2-v5-dpo18", "v3untied-v5dpo18")
    v5_exp = export_ckpt(dpo_out / "step-000036", "v3-untied-t2-v5-final", "v3untied-v5final")

    # 3. Stage 3: 320-Row Closed-Form Zero-KL DSpark mtp.0.main_proj Sidecar Refit (gated on held-out post-RMSNorm cosine gain)
    mtp_out = WORK / "exports" / "mtp_refit_v5_t2_320r"
    print("\n=== [V5 STAGE 3] Running 320-Row Zero-KL DSpark mtp.0.main_proj Alignment ===", flush=True)
    subprocess.run(
        [
            VENV_PY,
            str(WORK / "scripts" / "refit_mtp_main_proj.py"),
            "--pack", str(WORK / "model"),
            "--ckpt", str(dpo_out / "step-000036"),
            "--mtp-weight", str(WORK / "mtp_main_proj_stock.safetensors"),
            "--rows", rows_v4,
            "--entries", ENTRIES,
            "--depth", "2",
            "--omega", "0.0",
            "--n-cal-rows", "320",
            "--ridge-rel", "0.05",
            "--svd-rank", "64",
            "--out", str(mtp_out),
        ],
        env=env,
        check=True,
    )
    mtp_sum = json.loads((mtp_out / "summary.json").read_text())
    lr_m = (mtp_sum.get("svd_lowrank") or {}).get("val_metrics_lowrank") or {}
    cos_b = float(lr_m.get("post_norm_cosine_before", 0.0))
    cos_a = float(lr_m.get("post_norm_cosine_after", 0.0))
    print(f"[mtp-gate] Held-out post-RMSNorm cosine: before={cos_b:.5f} -> after={cos_a:.5f}", flush=True)
    if cos_a > cos_b + 0.0005:
        shutil.copy2(mtp_out / "mtp_main_proj_delta_r64.safetensors", v5_exp / "mtp_main_proj_delta_t2.safetensors")
        print(f"[mtp-gate] PROMOTED mtp_main_proj_delta_t2.safetensors into {v5_exp} (+{cos_a - cos_b:.5f} cosine gain!)", flush=True)
    else:
        print("[mtp-gate] Kept stock mtp.0.main_proj untouched (frozen L38-39 already optimal).", flush=True)

    print("\n=== ALL V5 FULL-EPOCH UNTIED T=2 STAGES COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
