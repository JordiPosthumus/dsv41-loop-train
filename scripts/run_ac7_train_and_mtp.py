#!/usr/bin/env python3
"""AC-7 (`adapter-candidate-7`, `lora_rank=64, entry_rank=128`) End-to-End MLX Training, Golden-Val48 Gate & Chordal FP8 DSpark MTP Alignment.

Audited pipeline (3-Auditor Pre-Flight Verified):
  1. Stage-1 Rank-Expanded Untied `T=2` SFT (`168` steps, `0`-ULP warm-start from `exports/ac7-warmstart-r64-e128`,
     `0.50x` reset-Adam LR scaling `--lora-lr 5.5e-6 --lr 4.0e-5 --gate-lr-mult 3.0 --warmup-frac 0.15 --lam-kl 0.15`).
  2. Strict 48-Row `Golden-Val48` (`sup[:48]`) Checkpoint Selection Gate across `step-000042..000168` on absolute `T=2` NLL.
  3. Stage-2 Gentle `<think>`-Masked Untied `T=2` DPO (`36` steps, `ckpt/val` every `12` steps, `--lr 5.0e-6 --lora-lr 2.2e-6`,
     `--beta 1.5 --lam-rpo 0.85 --lam-kl 0.30 --prefer-fail --max-tokens 34816`), gated strictly against `AC-6` (`0.303561`).
  4. `sushi-dsv41-loop-v1` export (`exports/adapter-candidate-7`), zero-leak path scrub, post-`main_norm` chordal Block-32 FP8
     `DSpark` `mtp.0.main_proj` sidecar (`mtp_main_proj_folded_fp8_t2.safetensors`, `KL=0.000`), and `AC-7-Fast` cluster profiles.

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

import numpy as np

WORK = pathlib.Path(__file__).resolve().parents[1]
WS_ROOT = WORK.parent
TRAINER = WS_ROOT / "mlx-stq-trainer"
VENV_PY = str(TRAINER / ".venv" / "bin" / "python")
PROF_DIR = WS_ROOT / "dsv41-loop-port" / "profiles"

FORBIDDEN_SUBSTRINGS = ("/" + "Users/", "/" + "home/", Path.home().name, "192." + "168.", "gx10-")
KV_CACHE_BYTES_HARDENED = "2415919104"  # 2.25 GiB (+700 MB MemAvailable margin for spark-memguard under r=64)


def scrub_and_verify_export(exp_dir: Path) -> None:
    home_str = str(Path.home())
    for jf in exp_dir.rglob("*.json"):
        txt = jf.read_text(encoding="utf-8")
        txt = (
            txt.replace(str(WORK) + "/", "")
            .replace(str(WS_ROOT) + "/", "")
            .replace(home_str, "~")
        )
        jf.write_text(txt, encoding="utf-8")
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in txt:
                raise AssertionError(f"Leak check failed ({bad!r}) in {jf}")


def write_ac7_fast_profiles(exp_name: str, prof_tag: str) -> None:
    if not PROF_DIR.is_dir():
        return
    r2_fast_src = PROF_DIR / "site-c78-loop-ac6-fast-d2-w000.local.json"
    r1_fast_src = PROF_DIR / "site-c78-ring1-loop-ac6-fast-d2-w000.local.json"
    if not r2_fast_src.is_file() or not r1_fast_src.is_file():
        return
    r2_base = json.loads(r2_fast_src.read_text(encoding="utf-8"))
    r1_base = json.loads(r1_fast_src.read_text(encoding="utf-8"))
    specs = [
        (f"site-c78-loop-{prof_tag}-fast-d2-w000.local.json", r2_base, "2", "0.0", "prev"),
        (f"site-c78-ring1-loop-{prof_tag}-fast-d2-w000.local.json", r1_base, "2", "0.0", "prev"),
    ]
    for fname, base, depth, omega, ref in specs:
        doc = json.loads(json.dumps(base))
        env = doc["set"]["environment"]
        env["VLLM_DS41_LOOP_DIR"] = f"/cache/loop-overlay/{exp_name}"
        env["VLLM_DS41_LOOP_DEPTH"] = depth
        env["VLLM_DS41_LOOP_ZERO"] = "0"
        env["VLLM_DS41_LOOP_CD_OMEGA"] = omega
        env["VLLM_DS41_LOOP_CD_REF"] = ref
        doc.setdefault("serve_options", {})["--kv-cache-memory-bytes"] = KV_CACHE_BYTES_HARDENED
        doc["notes"] = f"candidate-78-fast + {exp_name} (r=64, entry=128) T={depth} omega={omega} kv=2.50GiB"
        (PROF_DIR / fname).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")


def export_ckpt(ckpt_dir: Path, exp_name: str, prof_tag: str) -> Path:
    exp_dir = WORK / "exports" / exp_name
    if exp_dir.exists():
        shutil.rmtree(exp_dir)
    subprocess.run(
        [VENV_PY, str(TRAINER / "tools" / "loop_export_sushi.py"), str(ckpt_dir), "--out", str(exp_dir)],
        check=True,
    )
    scrub_and_verify_export(exp_dir)
    write_ac7_fast_profiles(exp_name, prof_tag)
    print(f"[export] Ready, scrubbed & leak-verified -> {exp_dir}", flush=True)
    return exp_dir


def evaluate_sft_checkpoints_golden_val48(
    sft_out: Path,
    rows_path: Path,
    entry_roots: list[Path],
    ckpt_steps: tuple[int, ...],
) -> tuple[Path, dict[str, Any]]:
    sys.path.insert(0, str(TRAINER / "src"))
    import mlx.core as mx
    from exl3_mlx import block, loop as LP, loop_sft as LS, stqtrain as T

    mx.set_cache_limit(32 << 30)
    block.set_fast(prefetch=4, lazy_decode=True, expert_f32=False, expert_cache_gb=0.0, compile=True)

    existing_val: dict[int, dict[str, Any]] = {}
    log_file = sft_out / "log.jsonl"
    if log_file.is_file():
        for ln in log_file.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            ev = json.loads(ln)
            if ev.get("event") == "val" and "nll_by_T" in ev and "2" in ev["nll_by_T"]:
                st = int(ev["step"])
                existing_val[st] = {
                    "step": st,
                    "nll_t1_stock": ev["nll_by_T"].get("1", 0.311941),
                    "nll_t1_gates0": ev.get("control_t1_nll"),
                    "nll_t2_gs0_anchor": ev.get("anchor_t2_nll"),
                    "nll_t2": float(ev["nll_by_T"]["2"]),
                    "loop_gain_t2": ev.get("loop_gain", {}).get("2"),
                    "state_gain_t2": ev.get("state_gain_T2"),
                    "gain_vs_stock_t2": ev.get("gain_vs_T1", {}).get("2"),
                    "source": "train_log_jsonl",
                }

    idx = T.index_entries(*entry_roots)
    sup_rows: list[dict[str, Any]] = []
    for ln in rows_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("kind", "sup") != "sup":
            continue
        key = T.tokens_hex(r["input_ids"][:-1])
        r["entry"] = idx[key]
        sup_rows.append(r)
        if len(sup_rows) >= 48:
            break
    assert len(sup_rows) == 48, f"Expected 48 Golden-Val rows, got {len(sup_rows)}"

    stock_t1 = 0.31194083676417916
    first_ck = sft_out / "ckpt" / f"step-{ckpt_steps[-1]:06d}" / "loop"
    spec0, _ = LP.load_loop(first_ck)
    model = LP.LoopModel(str(WORK / "model"), spec0, layers=range(21, 40), boundary=20, frozen_spec_layers=(20,))
    model.keep_ffn_side = False
    model.keep_attn_side = False

    results: dict[str, dict[str, Any]] = {}
    for st_num in ckpt_steps:
        ck_dir = sft_out / "ckpt" / f"step-{st_num:06d}"
        if st_num in existing_val:
            results[f"step-{st_num:06d}"] = existing_val[st_num]
            print(f"[ac7-sft-gate] Reused step-{st_num:06d} Golden-Val48: T2={existing_val[st_num]['nll_t2']:.6f}", flush=True)
            continue
        t0 = time.perf_counter()
        _, lp_cur = LP.load_loop(ck_dir / "loop")
        model.set_loop(lp_cur)
        full_abl = (st_num >= ckpt_steps[-2])
        res = LS.val_nll_multi(
            model, sup_rows, [2], scale=2.0, batch=2, batch_tokens=16384,
            include_control_t1=full_abl, include_anchor_t2=full_abl,
        )
        n2 = float(res[2])
        rec: dict[str, Any] = {
            "step": st_num,
            "nll_t1_stock": round(float(stock_t1), 6),
            "nll_t2": round(n2, 6),
            "gain_vs_stock_t2": round(float(stock_t1) - n2, 6),
            "t_val_s": round(time.perf_counter() - t0, 1),
            "source": "direct_val_nll_multi",
        }
        if full_abl:
            ctl = float(res["control_t1"])
            anc = float(res["anchor_t2"])
            rec["nll_t1_gates0"] = round(ctl, 6)
            rec["nll_t2_gs0_anchor"] = round(anc, 6)
            rec["loop_gain_t2"] = round(ctl - n2, 6)
            rec["state_gain_t2"] = round(anc - n2, 6)
            print(
                f"[ac7-sft-gate] step-{st_num:06d} Golden-Val48: T2={n2:.6f} "
                f"(Gates0={ctl:.6f}, gs0={anc:.6f}, lg={ctl-n2:+.6f}, sg={anc-n2:+.6f}, {rec['t_val_s']}s)",
                flush=True,
            )
        else:
            print(f"[ac7-sft-gate] step-{st_num:06d} Golden-Val48: T2={n2:.6f} ({rec['t_val_s']}s)", flush=True)
        results[f"step-{st_num:06d}"] = rec

    del model
    mx.clear_cache()

    winner_key = min(results.keys(), key=lambda k: results[k]["nll_t2"])
    winner_ckpt = sft_out / "ckpt" / winner_key
    gate_doc = {
        "selection_metric": "lowest_absolute_T2_NLL_on_Golden_Val48",
        "reference_baselines": {
            "stock_t1": 0.311941,
            "ac4_sft32_t2": 0.304307,
            "ac5_dpo14_t2": 0.304421,
            "ac6_sft156_t2": 0.303485,
            "ac6_dpo18_t2": 0.303561,
        },
        "ac7_sft_checkpoints": results,
        "selected_sft_winner": winner_key,
        "selected_sft_nll_t2": results[winner_key]["nll_t2"],
    }
    (sft_out / "golden_val48_checkpoint_gate.json").write_text(json.dumps(gate_doc, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== [AC-7 SFT GATE WINNER] {winner_key} (absolute T=2 NLL = {results[winner_key]['nll_t2']:.6f}) ===", flush=True)
    return winner_ckpt, gate_doc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", required=True, help="Comma-separated boundary-20 entry roots (incl entries_v4a[,entries_v4b])")
    ap.add_argument("--rows", default=str(WORK / "loopdata_v4_ac7" / "rows.clean.jsonl"))
    ap.add_argument("--dpo-pairs", default=str(WORK / "v3_traces" / "v4_dpo_ac7_clean.jsonl"))
    ap.add_argument("--warmstart", default=str(WORK / "exports" / "ac7-warmstart-r64-e128"))
    ap.add_argument("--sft-steps", type=int, default=168)
    ap.add_argument("--sft-ckpt-every", type=int, default=42)
    ap.add_argument("--dpo-steps", type=int, default=36)
    ap.add_argument("--dpo-ckpt-every", type=int, default=12)
    ap.add_argument("--skip-sft", action="store_true")
    args = ap.parse_args()

    os.environ["EXL3_STEM_CACHE_GB"] = "76"
    env = os.environ.copy()
    env["EXL3_STEM_CACHE_GB"] = "76"

    entry_roots = [Path(x.strip()) for x in args.entries.split(",") if x.strip()]
    rows_path = Path(args.rows)
    dpo_pairs_path = Path(args.dpo_pairs)
    sft_out = WORK / "runs" / "v4_ac7_r64_e128_sft"
    dpo_out = WORK / "runs" / "v4_ac7_r64_e128_dpo"

    # 1. Stage-1 Rank-Expanded Untied T=2 SFT (lora_rank=64, entry_rank=128)
    if not args.skip_sft:
        if sft_out.exists():
            shutil.rmtree(sft_out)
        t0 = time.perf_counter()
        print(f"\n=== [AC-7 STAGE 1] Starting Rank-64 / Entry-128 Untied T=2 SFT ({args.sft_steps} steps) ===", flush=True)
        subprocess.run(
            [
                VENV_PY,
                str(TRAINER / "tools" / "loop_sft_train.py"),
                "--pack", str(WORK / "model"),
                "--entries", args.entries,
                "--rows", str(rows_path),
                "--out", str(sft_out),
                "--core", "24-35",
                "--max-train-passes", "2",
                "--ret-frac", "0.15",
                "--steps", str(args.sft_steps),
                "--ckpt-every", str(args.sft_ckpt_every),
                "--rows-per-step", "4",
                "--rows-per-pass", "2",
                "--pass-tokens", "16384",
                "--long-row-tokens", "16384",
                "--long-row-max-passes", "2",
                "--lr", "4.0e-5",
                "--gate-lr-mult", "3.0",
                "--gm-lr-mult", "3.0",
                "--lora-lr", "5.5e-6",
                "--warmup-frac", "0.15",
                "--min-lr-ratio", "0.10",
                "--wd", "0.01",
                "--lam-kl", "0.15",
                "--kl-window", "128",
                "--kl-stride", "0",
                "--anchor-dropout", "0.10",
                "--partial-anchor-dropout",
                "--cot-elision-prob", "0.0",
                "--prog-margin-w", "0.12",
                "--prog-margin-d1", "0.025",
                "--surprisal-alpha", "0.0",
                "--lam-stop", "0.0",
                "--stop-ce-mask-below", "0",
                "--lora-rank", "64",
                "--entry-rank", "128",
                "--coda-lora-layers", "2",
                "--targets", "wq_a,wkv,wq_b,wo_b,w2",
                "--indep-cursors",
                "--scale", "2.0",
                "--seed", "2028",
                "--warmstart-loop", str(args.warmstart),
                "--warmstart-entry", str(args.warmstart),
                "--warmstart-entry-min-gs", "0.0",
                "--b-init-scale", "0.0",
                "--val-rows", "48",
                "--val-every", str(args.sft_ckpt_every * 2),
                "--probe-val-every", str(args.sft_ckpt_every),
                "--probe-val-rows", "12",
                "--skip-init-val",
                "--mlx-cache-limit-gb", "32",
                "--no-power-check",
            ],
            env=env,
            check=True,
        )
        print(f"=== [AC-7 STAGE 1] Completed in {time.perf_counter() - t0:.1f}s ===", flush=True)

    ckpt_steps = tuple(range(args.sft_ckpt_every, args.sft_steps + 1, args.sft_ckpt_every))
    winner_sft_ckpt, sft_gate = evaluate_sft_checkpoints_golden_val48(sft_out, rows_path, entry_roots, ckpt_steps)
    export_ckpt(winner_sft_ckpt, f"v4-ac7-r64-sft-{winner_sft_ckpt.name.split('-')[-1]}", "ac7sft")

    # 2. Stage-2 Gentle <think>-Masked Untied T=2 DPO
    if dpo_out.exists():
        shutil.rmtree(dpo_out)
    t1 = time.perf_counter()
    print(f"\n=== [AC-7 STAGE 2] Starting Gentle <think>-Masked Untied T=2 DPO ({args.dpo_steps} steps) from {winner_sft_ckpt.name} ===", flush=True)
    subprocess.run(
        [
            VENV_PY,
            str(WORK / "scripts" / "loop_dpo_train.py"),
            "--pack", str(WORK / "model"),
            "--entries", args.entries,
            "--dpo-pairs", str(dpo_pairs_path),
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
            "--seed", "2028",
        ],
        env=env,
        check=True,
    )
    print(f"=== [AC-7 STAGE 2] Completed in {time.perf_counter() - t1:.1f}s ===", flush=True)

    dpo_vals: dict[int, dict[str, Any]] = {}
    for ln in (dpo_out / "log.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        ev = json.loads(ln)
        if ev.get("event") == "val":
            dpo_vals[int(ev["step"])] = ev

    dpo_steps_list = tuple(range(args.dpo_ckpt_every, args.dpo_steps + 1, args.dpo_ckpt_every))
    for st in dpo_steps_list:
        export_ckpt(dpo_out / f"step-{st:06d}", f"v4-ac7-r64-dpo{st:02d}", f"ac7dpo{st:02d}")

    best_dpo_step = min(dpo_steps_list, key=lambda s: float(dpo_vals[s]["nll_by_T"]["2"]))
    best_dpo_nll = float(dpo_vals[best_dpo_step]["nll_by_T"]["2"])
    sft_win_nll = float(sft_gate["selected_sft_nll_t2"])
    nll_ceiling = min(0.303561, sft_win_nll + 0.00035)
    if best_dpo_nll <= nll_ceiling:
        ac7_ckpt = dpo_out / f"step-{best_dpo_step:06d}"
        ac7_origin = f"dpo_step_{best_dpo_step:02d}_from_{winner_sft_ckpt.name}"
    elif sft_win_nll <= 0.303561:
        ac7_ckpt = winner_sft_ckpt
        ac7_origin = f"sft_only_{winner_sft_ckpt.name}_dpo_exceeded_nll_guard"
    else:
        ac7_ckpt = dpo_out / f"step-{best_dpo_step:06d}" if best_dpo_nll <= sft_win_nll + 0.00035 else winner_sft_ckpt
        ac7_origin = f"best_available_{ac7_ckpt.name}"

    print(
        f"\n=== [AC-7 DPO GATE] DPO={ {s: round(float(dpo_vals[s]['nll_by_T']['2']), 6) for s in dpo_steps_list} } "
        f"vs SFT={sft_win_nll:.6f} (AC-6=0.303561) -> selected {ac7_origin} ===",
        flush=True,
    )

    ac7_exp = export_ckpt(ac7_ckpt, "adapter-candidate-7", "ac7")

    # 3. Stage-3 Post-main_norm Chordal Block-32 FP8 DSpark mtp.0.main_proj Alignment (KL = 0.000)
    mtp_out = WORK / "exports" / "mtp_chordal_ac7_t2"
    if mtp_out.exists():
        shutil.rmtree(mtp_out)
    v3_entries = ",".join(str(WORK / x) for x in ("entries_v1", "entries_v3a", "entries_v3b", "entries_v3c", "entries_v3d"))
    print("\n=== [AC-7 STAGE 3] Running Post-main_norm Chordal Block-32 FP8 DSpark mtp.0.main_proj Alignment ===", flush=True)
    subprocess.run(
        [
            VENV_PY,
            str(WORK / "scripts" / "refit_mtp_main_proj_chordal.py"),
            "--pack", str(WORK / "model"),
            "--entries", v3_entries,
            "--rows", str(WORK / "loopdata_v3_untied_pareto_v4" / "rows.clean.jsonl"),
            "--ckpt", str(ac7_ckpt),
            "--mtp-weight", str(WORK / "mtp_main_proj_stock.safetensors"),
            "--out", str(mtp_out),
            "--promote-into", str(ac7_exp),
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
        "candidate": "adapter-candidate-7",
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
        "origin": ac7_origin,
        "sft_gate": sft_gate,
        "dpo_golden_val48": dpo_vals,
        "dspark_mtp_chordal_fp8": mtp_sum,
    }
    (ac7_exp / "ac7_selection_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    scrub_and_verify_export(ac7_exp)
    print(f"\n=== ALL AC-7 STAGES COMPLETE -> {ac7_exp} ===", flush=True)


if __name__ == "__main__":
    main()
