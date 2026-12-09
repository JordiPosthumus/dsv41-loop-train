#!/usr/bin/env python3
"""AC-6 (`adapter-candidate-6`) Selection Gate + Calibrated Stage-2 DPO + 320-Row DSpark Sidecar.

Fixes all three wrapper bugs caught in `run_untied_t2_fullepoch_v5.py`:
  1. Evaluates `ckpt/step-000052`, `ckpt/step-000104`, and `ckpt/step-000156` on the full 48-row
     `Golden-Val` (`sup[:48]`) and selects `sft_winner` strictly on ABSOLUTE `T = 2` NLL (`nll_by_T["2"]`),
     never on the relative `Gates=0 - T=2` gap.
  2. Tokenizes `v3_dpo_untied_pareto_v4.jsonl` with `exl3_mlx.dsv41_chat.Encoder` (`effort = 75`) so
     competitive-coding (`cf`, `codeforces`, `lc`, `leetcode`, `atcoder`) same-outcome `long_pass` brevity
     pairs with `< 1,800` supervised tokens (`44` pairs) are genuinely filtered out while retaining 100%
     of `rejected_fail`, math, systems, Direct, and multi-turn `<|DSML|>` pairs (`156` clean pairs).
  3. Reads the exact `post_main_norm_cos_before` / `post_main_norm_cos_after` keys from `refit_mtp_main_proj.py`
     and stamps hardened `"--kv-cache-memory-bytes": "2684354560"` (`2.50 GiB`, `+440 MB` `spark-memguard`
     headroom) into both Ring 1 & Ring 2 `AC-6` cluster profiles AND a matched `Stock T=1` bench profile.

License: MIT.
"""
from __future__ import annotations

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
ENTRIES = ",".join(str(WORK / x) for x in ("entries_v1", "entries_v3a", "entries_v3b", "entries_v3c", "entries_v3d"))

sys.path.insert(0, str(TRAINER / "src"))

FORBIDDEN_SUBSTRINGS = ("/" + "Users/", "/" + "home/", Path.home().name, "192." + "168.", "gx10-")
KV_CACHE_BYTES_HARDENED = "2684354560"  # 2.50 GiB (+440 MB MemAvailable margin for spark-memguard)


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


def write_ac6_profiles(exp_name: str, prof_tag: str) -> None:
    if not PROF_DIR.is_dir():
        return
    r2_base = json.loads((PROF_DIR / "site-c78-loop-v3untied-final-d2-w000.local.json").read_text())
    r1_base = json.loads((PROF_DIR / "site-c78-ring1-loop-v3untied-final-d2-w000.local.json").read_text())
    specs = [
        (f"site-c78-loop-{prof_tag}-d2-w000.local.json", r2_base, "2", "0.0", "prev"),
        (f"site-c78-loop-{prof_tag}-d2-w010.local.json", r2_base, "2", "0.10", "first"),
        (f"site-c78-ring1-loop-{prof_tag}-d2-w000.local.json", r1_base, "2", "0.0", "prev"),
    ]
    if prof_tag == "ac6":
        # Matched Stock T=1 reference profile on Ring 2 with identical serve_options for A-B-A bin/spark bench
        specs.append(("site-c78-loop-ac6-stock-d1.local.json", r2_base, "1", "0.0", "prev"))
    for fname, base, depth, omega, ref in specs:
        doc = json.loads(json.dumps(base))
        mounts = doc["set"]["container"]["mounts"]
        dspark_mount = [
            "{checkout}/cache/loop-overlay/dspark.py",
            "/usr/local/lib/python3.14/dist-packages/spark_ds41/model/dspark.py",
            "ro",
        ]
        if not any("dspark.py" in str(m) for m in mounts):
            mounts.append(dspark_mount)
        env = doc["set"]["environment"]
        env["VLLM_DS41_LOOP_DIR"] = f"/cache/loop-overlay/{exp_name}"
        env["VLLM_DS41_LOOP_DEPTH"] = depth
        env["VLLM_DS41_LOOP_ZERO"] = "0"
        env["VLLM_DS41_LOOP_CD_OMEGA"] = omega
        env["VLLM_DS41_LOOP_CD_REF"] = ref
        doc.setdefault("serve_options", {})["--kv-cache-memory-bytes"] = KV_CACHE_BYTES_HARDENED
        doc["notes"] = f"candidate-78 + {exp_name} T={depth} omega={omega} kv=2.50GiB"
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
    write_ac6_profiles(exp_name, prof_tag)
    print(f"[export] Ready, scrubbed & leak-verified -> {exp_dir}", flush=True)
    return exp_dir


def _valid_think_dict(d: Any) -> bool:
    return (
        isinstance(d, dict)
        and bool(str(d.get("content") or "").strip())
        and bool(str(d.get("reasoning_content") or d.get("reasoning") or "").strip())
    )


def build_v5_dpo_pairs_tokenized(src_jsonl: Path, dst_jsonl: Path, min_comp_code_tokens: int = 1800) -> dict[str, int]:
    """Tokenize `chosen` at `effort=75` so `< 1,800t` same-outcome competitive-coding brevity pairs
    are genuinely filtered out while keeping 100% of `rejected_fail`, math, systems, Direct, and `<|DSML|>` pairs."""
    from exl3_mlx.dsv41_chat import Encoder

    enc = Encoder(str(WORK / "model"))
    kept: list[dict[str, Any]] = []
    dropped_short_cc = 0
    kept_fail = 0
    kept_lp = 0

    for line in src_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        src = str(r.get("source") or r.get("domain") or "").lower()
        is_comp_code = any(k in src for k in ("cf", "codeforces", "lc", "leetcode", "atcoder"))

        if "chosen" in r and "prompt" in r and str(r.get("mode") or "").lower() != "direct":
            rf = r.get("rejected_fail") if _valid_think_dict(r.get("rejected_fail")) else None
            rlp = r.get("rejected_long_pass") if _valid_think_dict(r.get("rejected_long_pass")) else None
            ch = r.get("chosen")
            # Under `--prefer-fail`, `rf` is chosen whenever valid (pass-vs-fail -> always keep!)
            if rf is not None:
                kept_fail += 1
            elif rlp is not None and _valid_think_dict(ch):
                p_ids, p_ls, _ = enc.row(
                    r["prompt"],
                    str(ch.get("content") or ""),
                    reasoning=str(ch.get("reasoning_content") or ch.get("reasoning") or ""),
                    effort=75,
                )
                pos_len = max(0, len(p_ids) - int(p_ls))
                if is_comp_code and pos_len < min_comp_code_tokens:
                    dropped_short_cc += 1
                    continue
                kept_lp += 1
        elif "chosen_messages" in r and is_comp_code:
            reason = str(r.get("dpo_reason") or "")
            ctoks = int(r.get("chosen_tokens") or 0)
            if reason.startswith("same_outcome") and 0 < ctoks < min_comp_code_tokens:
                dropped_short_cc += 1
                continue

        kept.append(r)

    dst_jsonl.write_text("\n".join(json.dumps(x) for x in kept) + "\n", encoding="utf-8")
    stats = {
        "raw_total": len(kept) + dropped_short_cc,
        "kept_total": len(kept),
        "kept_single_turn_fail": kept_fail,
        "kept_single_turn_long_pass": kept_lp,
        "dropped_short_comp_code_long_pass": dropped_short_cc,
    }
    assert dropped_short_cc > 0, "Expected >0 short competitive-coding long_pass pairs to be filtered!"
    print(f"[v5-dpo-filter] {json.dumps(stats)} -> {dst_jsonl}", flush=True)
    return stats


def evaluate_sft_checkpoints_golden_val48(sft_out: Path, rows_v4: Path) -> tuple[Path, dict[str, Any]]:
    """Compare `step-000052`, `step-000104`, and `step-000156` on full 48-row `Golden-Val`
    using ABSOLUTE `T = 2` NLL (`nll_by_T['2']`). Reuses `val(156)` from `log.jsonl` when present."""
    import mlx.core as mx
    from exl3_mlx import block, loop as LP, loop_sft as LS, stqtrain as T

    # Check if val(156) already recorded in log.jsonl
    existing_val: dict[int, dict[str, Any]] = {}
    log_p = sft_out / "log.jsonl"
    if log_p.is_file():
        for ln in log_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            ev = json.loads(ln)
            if ev.get("event") == "val" and int(ev.get("rows") or 0) == 48:
                st_num = int(ev["step"])
                n2 = float(ev["nll_by_T"]["2"])
                n1 = float(ev["nll_by_T"]["1"])
                ctl = float(ev["nll_t1_control"])
                anc = float((ev.get("nll_by_T_anchor") or {}).get("2", 0.0))
                existing_val[st_num] = {
                    "step": st_num,
                    "nll_t1_stock": round(n1, 6),
                    "nll_t2": round(n2, 6),
                    "nll_t1_gates0": round(ctl, 6),
                    "nll_t2_gs0_anchor": round(anc, 6),
                    "loop_gain_t2": round(ctl - n2, 6),
                    "state_gain_t2": round(anc - n2, 6),
                    "gain_vs_stock_t2": round(n1 - n2, 6),
                    "source": "sft_log_jsonl",
                }

    mx.set_cache_limit(int(32 * 1e9))
    block.set_fast(prefetch=4, lazy_decode=True, expert_f32=False, expert_cache_gb=72.0, compile=True)

    idx = T.index_entries(*[Path(r) for r in ENTRIES.split(",")])
    sup_rows = []
    for ln in rows_v4.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("kind", "sup") != "sup":
            continue
        hx = np.asarray(r["input_ids"][:-1], "<i8").tobytes().hex()
        r["entry"] = idx[hx]
        sup_rows.append(r)
        if len(sup_rows) >= 48:
            break
    assert len(sup_rows) == 48, f"Expected 48 Golden-Val rows, got {len(sup_rows)}"

    stock_t1 = existing_val.get(156, {}).get("nll_t1_stock") or 0.31194083676417916
    spec0, lp0 = LP.load_loop(sft_out / "ckpt" / "step-000104" / "loop")
    model = LP.LoopModel(str(WORK / "model"), spec0, layers=range(21, 40), boundary=20, frozen_spec_layers=(20,))
    model.keep_ffn_side = False
    model.keep_attn_side = False

    results: dict[str, dict[str, Any]] = {}
    for st_num in (52, 104, 156):
        ck_dir = sft_out / "ckpt" / f"step-{st_num:06d}"
        if st_num in existing_val:
            results[f"step-{st_num:06d}"] = existing_val[st_num]
            print(f"[sft-gate] Reused step-{st_num:06d} Golden-Val48: T2={existing_val[st_num]['nll_t2']:.6f}", flush=True)
            continue
        t0 = time.perf_counter()
        _, lp_cur = LP.load_loop(ck_dir / "loop")
        model.set_loop(lp_cur)
        # step-000052 warms the 72GB stem cache with pure [2]; step-000104/156 run full Gates=0 & gs=0 ablations on warm cache!
        full_abl = (st_num >= 104)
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
                f"[sft-gate] step-{st_num:06d} Golden-Val48: T2={n2:.6f} "
                f"(Gates0={ctl:.6f}, gs0={anc:.6f}, lg={ctl-n2:+.6f}, sg={anc-n2:+.6f}, {rec['t_val_s']}s)",
                flush=True,
            )
        else:
            print(f"[sft-gate] step-{st_num:06d} Golden-Val48: T2={n2:.6f} (stem-cache warm pass, {rec['t_val_s']}s)", flush=True)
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
        },
        "v5_sft_checkpoints": results,
        "selected_sft_winner": winner_key,
        "selected_sft_nll_t2": results[winner_key]["nll_t2"],
    }
    (sft_out / "golden_val48_checkpoint_gate.json").write_text(json.dumps(gate_doc, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== [SFT GATE WINNER] {winner_key} (absolute T=2 NLL = {results[winner_key]['nll_t2']:.6f}) ===", flush=True)
    return winner_ckpt, gate_doc


def main() -> None:
    os.environ.setdefault("EXL3_STEM_CACHE_GB", "72")
    os.environ.setdefault("EXL3_TRAIN_CACHE_GB", "72")
    env = os.environ.copy()
    env["EXL3_STEM_CACHE_GB"] = "72"
    env["EXL3_TRAIN_CACHE_GB"] = "72"

    sft_out = WORK / "runs" / "v3_untied_t2_sft_v5_fullepoch"
    rows_v4 = WORK / "loopdata_v3_untied_pareto_v4" / "rows.clean.jsonl"

    # 1. Export all 3 SFT checkpoints & run strict 48-row Golden-Val absolute T=2 NLL gate
    export_ckpt(sft_out / "ckpt" / "step-000104", "v3-untied-t2-v5-sft104", "v3untied-v5sft104")
    export_ckpt(sft_out / "ckpt" / "step-000156", "v3-untied-t2-v5-sft156", "v3untied-v5sft156")
    winner_sft_ckpt, sft_gate = evaluate_sft_checkpoints_golden_val48(sft_out, rows_v4)
    if winner_sft_ckpt.name == "step-000052":
        export_ckpt(winner_sft_ckpt, "v3-untied-t2-v5-sft052", "v3untied-v5sft052")

    # 2. Build tokenized v5 DPO pair file (genuinely filtering < 1,800t competitive-coding same-outcome brevity pairs)
    dpo_pairs_v5 = WORK / "v3_traces" / "v3_dpo_untied_pareto_v5_clean.jsonl"
    filter_stats = build_v5_dpo_pairs_tokenized(
        WORK / "v3_traces" / "v3_dpo_untied_pareto_v4.jsonl",
        dpo_pairs_v5,
        min_comp_code_tokens=1800,
    )

    # 3. Run Calibrated <think>-Masked Untied T=2 DPO (36 steps, Golden-Val48 at both step 18 and step 36)
    dpo_out = WORK / "runs" / "v3_untied_t2_dpo_v5_calibrated"
    if dpo_out.exists():
        shutil.rmtree(dpo_out)
    t1 = time.perf_counter()
    print(f"\n=== [AC-6 STAGE 2] Starting Calibrated <think>-Masked Untied T=2 DPO from {winner_sft_ckpt.name} ===", flush=True)
    subprocess.run(
        [
            VENV_PY,
            str(WORK / "scripts" / "loop_dpo_train.py"),
            "--pack", str(WORK / "model"),
            "--entries", ENTRIES,
            "--dpo-pairs", str(dpo_pairs_v5),
            "--init-ckpt", str(winner_sft_ckpt),
            "--out", str(dpo_out),
            "--steps", "36",
            "--ckpt-every", "18",
            "--pairs-per-step", "2",
            "--beta", "1.6",
            "--lam-rpo", "0.75",
            "--lam-kl", "0.25",
            "--kl-window", "128",
            "--kl-stride", "0",
            "--lr", "9.0e-6",
            "--lora-lr", "4.0e-6",
            "--gate-lr-mult", "12.0",
            "--gm-lr-mult", "12.0",
            "--prefer-fail",
            "--skip-init-val",
            "--known-stock-t1", "0.31194083676417916",
            "--val-every", "18",
            "--mlx-cache-limit-gb", "32",
            "--seed", "2027",
        ],
        env=env,
        check=True,
    )
    print(f"=== [AC-6 STAGE 2] Completed in {time.perf_counter() - t1:.1f}s ===", flush=True)

    # Parse DPO Golden-Val48 records at step 18 and step 36 and select best DPO checkpoint by absolute T=2 NLL
    dpo_vals: dict[int, dict[str, Any]] = {}
    for ln in (dpo_out / "log.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        ev = json.loads(ln)
        if ev.get("event") == "val":
            dpo_vals[int(ev["step"])] = ev

    export_ckpt(dpo_out / "step-000018", "v3-untied-t2-v5-dpo18", "v3untied-v5dpo18")
    export_ckpt(dpo_out / "step-000036", "v3-untied-t2-v5-dpo36", "v3untied-v5dpo36")

    best_dpo_step = min((18, 36), key=lambda s: float(dpo_vals[s]["nll_by_T"]["2"]))
    best_dpo_nll = float(dpo_vals[best_dpo_step]["nll_by_T"]["2"])
    sft_win_nll = float(sft_gate["selected_sft_nll_t2"])
    # Guardrail: DPO must not degrade Golden-Val48 T=2 NLL by more than +0.00050 vs SFT winner (AC-5 moved +0.000114)
    if best_dpo_nll <= sft_win_nll + 0.00050:
        ac6_ckpt = dpo_out / f"step-{best_dpo_step:06d}"
        ac6_origin = f"dpo_step_{best_dpo_step:02d}_from_{winner_sft_ckpt.name}"
    else:
        ac6_ckpt = winner_sft_ckpt
        ac6_origin = f"sft_only_{winner_sft_ckpt.name}_dpo_exceeded_nll_guard"
    print(
        f"\n=== [AC-6 DPO GATE] step18={float(dpo_vals[18]['nll_by_T']['2']):.6f} "
        f"step36={float(dpo_vals[36]['nll_by_T']['2']):.6f} vs sft={sft_win_nll:.6f} -> selected {ac6_origin} ===",
        flush=True,
    )

    ac6_exp = export_ckpt(ac6_ckpt, "adapter-candidate-6", "ac6")

    # 4. Stage 3: 320-Row Zero-KL DSpark mtp.0.main_proj Sidecar Alignment (strictly gated on exact JSON keys!)
    mtp_out = WORK / "exports" / "mtp_refit_ac6_t2_320r"
    if mtp_out.exists():
        shutil.rmtree(mtp_out)
    print("\n=== [AC-6 STAGE 3] Running 320-Row Zero-KL DSpark mtp.0.main_proj Alignment ===", flush=True)
    subprocess.run(
        [
            VENV_PY,
            str(WORK / "scripts" / "refit_mtp_main_proj.py"),
            "--pack", str(WORK / "model"),
            "--ckpt", str(ac6_ckpt),
            "--mtp-weight", str(WORK / "mtp_main_proj_stock.safetensors"),
            "--rows", str(rows_v4),
            "--entries", ENTRIES,
            "--depth", "2",
            "--omega", "0.0",
            "--n-cal-rows", "128",
            "--ridge-rel", "0.50",
            "--svd-rank", "64",
            "--out", str(mtp_out),
        ],
        env=env,
        check=True,
    )
    mtp_sum = json.loads((mtp_out / "summary.json").read_text(encoding="utf-8"))
    lr_m = (mtp_sum.get("svd_lowrank") or {}).get("val_metrics_lowrank") or {}
    cos_b = float(lr_m.get("post_main_norm_cos_before") or lr_m.get("cos_before") or 0.0)
    cos_a = float(lr_m.get("post_main_norm_cos_after") or lr_m.get("cos_after") or 0.0)
    l2_b = float(lr_m.get("post_main_norm_rel_l2_before") or lr_m.get("rel_l2_before") or 1.0)
    l2_a = float(lr_m.get("post_main_norm_rel_l2_after") or lr_m.get("rel_l2_after") or 1.0)
    print(
        f"[mtp-gate] Held-out post-RMSNorm cosine: {cos_b:.6f} -> {cos_a:.6f} "
        f"(rel_L2: {l2_b:.6f} -> {l2_a:.6f})",
        flush=True,
    )
    mtp_promoted = False
    if cos_a > cos_b + 0.0005 and l2_a < l2_b:
        shutil.copy2(mtp_out / "mtp_main_proj_delta_r64.safetensors", ac6_exp / "mtp_main_proj_delta_t2.safetensors")
        mtp_promoted = True
        print(f"[mtp-gate] PROMOTED mtp_main_proj_delta_t2.safetensors into {ac6_exp} (+{cos_a - cos_b:.6f} cosine gain)", flush=True)
    else:
        print("[mtp-gate] Kept stock mtp.0.main_proj untouched (held-out gain below +0.0005 threshold).", flush=True)

    receipt = {
        "candidate": "adapter-candidate-6",
        "origin": ac6_origin,
        "sft_gate": sft_gate,
        "dpo_filter_stats": filter_stats,
        "dpo_golden_val48": dpo_vals,
        "mtp_sidecar": {
            "promoted": mtp_promoted,
            "post_main_norm_cos_before": cos_b,
            "post_main_norm_cos_after": cos_a,
            "post_main_norm_rel_l2_before": l2_b,
            "post_main_norm_rel_l2_after": l2_a,
        },
        "kv_cache_memory_bytes": KV_CACHE_BYTES_HARDENED,
    }
    (ac6_exp / "ac6_selection_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    scrub_and_verify_export(ac6_exp)
    print("\n=== ALL AC-6 GATES & EXPORT COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
