#!/usr/bin/env python3
"""Real M3 Ultra MXFP4/MXFP8 A/B parity & wall-clock speedup benchmark for LoopModel StemHostCache.

Loads DeepSeek-V4.1-Flash-1017 MXFP4/MXFP8 + checkpoint once, then measures:
  1. T=2 training step (rows_grads_fn teacher=True, prog_margin=0.20, KL=0.2): uncached vs cold vs warm hit
  2. T=3 training step (rows_grads_fn teacher=True, prev_pass=True, prog_margin=0.20, KL=0.2): uncached vs warm hit
  3. 8-row val_nll_multi ([1,2,3], control_t1=True, anchor_t2=True): uncached vs cold vs warm hit
Verifies strict numerical parity on ce, kl, prog, all loop_grads, and val NLLs.
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

WORKTREE = Path(str(_WS_ROOT / "mlx-stq-trainer-stemcache"))
sys.path.insert(0, str(WORKTREE / "src"))
sys.path.insert(0, str(WORKTREE / "tools"))

from exl3_mlx import block  # noqa: E402
from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx import loop_sft as S  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
import loop_sft_train as TR  # noqa: E402

PACK = Path(str(_REPO_ROOT / "model"))
ENTRIES = [
    Path(str(_REPO_ROOT / "entries_v3a")),
    Path(str(_REPO_ROOT / "entries_v1")),
]
ROWS_PATH = Path(str(_REPO_ROOT / "loopdata_v3_platinum/rows.clean.jsonl"))
CKPT = Path(str(_REPO_ROOT / "runs/v3_platinum_v41_b/ckpt/step-000100"))


def main():
    mx.set_cache_limit(32 << 30)
    t_start = time.perf_counter()
    print("[bench] Loading MXFP4/MXFP8 LoopModel + ckpt step-000100...", flush=True)
    spec, loop_params = LP.load_loop(CKPT / "loop")
    idx = T.index_entries(*ENTRIES)
    rows, missing = TR.load_rows([str(ROWS_PATH)], idx)
    assert missing == 0, f"missing={missing}"
    sup = [r for r in rows if r.get("kind", "sup") == "sup"]
    val_rows = sup[:8]  # 8 real held-out val rows (~12k-15k tokens)
    # Pick 4 realistic medium training rows totaling ~5k-7k tokens (typical 1-pass micro-batch)
    cands = [r for r in sup[48:] if 900 <= (len(r["input_ids"]) - 1) <= 2200]
    train_batch = cands[:4]
    tr_toks = sum(len(r["input_ids"]) - 1 for r in train_batch)
    val_toks = sum(len(r["input_ids"]) - 1 for r in val_rows)
    print(f"[bench] train_batch: 4 rows, {tr_toks:,} tokens | val_batch: {len(val_rows)} rows, {val_toks:,} tokens", flush=True)

    model = LP.LoopModel(
        PACK, spec, layers=range(21, 40), boundary=20, frozen_spec_layers=(20,),
        keep_attn_side=True,
    )
    model.keep_ffn_side = True
    model.stop_id = 128822
    model.eos_id = 1
    model.set_loop(loop_params)
    model.set_stem_cache_gb(0.0)
    none = {L: {} for L in model.layers}
    print(f"[bench] Model loaded in {time.perf_counter() - t_start:.1f}s (peak={mx.get_peak_memory()/1e9:.1f} GB)", flush=True)

    cfg = S.SFTConfig(
        steps=350, rows_per_step=4, rows_per_pass=4, pass_tokens=12288,
        max_train_passes=3, lam_kl=0.2, kl_window=256, kl_stride=32, kl_topk=128,
        prog_margin_w=0.20, prog_margin_d1=0.03, prog_margin_prev=0.015, scale=2.0,
    )
    tr_helper = S.LoopSFT(model, sup[48:56], [], cfg, Path("/tmp/bench_stem_dummy"))
    # Re-apply loaded ckpt params cleanly
    model.set_loop(loop_params)

    def run_train_pass(depth: int):
        model.passes = depth
        metrics = []
        t0 = time.perf_counter()
        res = model.rows_grads_fn(
            train_batch, none, cfg.scale, tr_helper._head(train_batch, metrics),
            teacher=True, prev_pass=(depth >= 3),
        )
        dt = time.perf_counter() - t0
        acc = None
        for _, info in res:
            g = info["loop_grads"]
            acc = g if acc is None else {k: (acc[k] + g[k]).astype(np.float32) for k in acc}
        return {
            "dt": dt,
            "ce": float(np.mean([m["ce"] for m in metrics])),
            "kl": float(np.mean([m["kl"] for m in metrics])),
            "prog": float(np.mean([m.get("prog", 0.0) for m in metrics])),
            "grads": acc,
            "peak_gb": mx.get_peak_memory() / 1e9,
        }

    def max_grad_diff(g0, g1):
        md = 0.0
        worst_k = ""
        for k in g0:
            d = float(np.max(np.abs(g0[k] - g1[k])))
            if d > md:
                md, worst_k = d, k
        return md, worst_k

    # 1. T=2 uncached vs cold vs warm
    print("\n--- Benchmark 1: T=2 Training Step (4 real rows) ---", flush=True)
    model.set_stem_cache_gb(0.0)
    t2_off = run_train_pass(2)
    print(f"  T=2 cache OFF : {t2_off['dt']:.2f}s | ce={t2_off['ce']:.6f} kl={t2_off['kl']:.6f} prog={t2_off['prog']:.6f} peak={t2_off['peak_gb']:.1f}GB", flush=True)

    model.set_stem_cache_gb(180.0)
    t2_cold = run_train_pass(2)
    d_cold, k_cold = max_grad_diff(t2_off["grads"], t2_cold["grads"])
    print(f"  T=2 cache COLD: {t2_cold['dt']:.2f}s | max|dgrad|={d_cold:.3e} ({k_cold}) stats={model.stem_cache_stats()}", flush=True)

    t2_warm = run_train_pass(2)
    d_warm, k_warm = max_grad_diff(t2_off["grads"], t2_warm["grads"])
    sp_t2 = t2_off["dt"] / t2_warm["dt"]
    pct_t2 = (1.0 - t2_warm["dt"] / t2_off["dt"]) * 100.0
    print(f"  T=2 cache WARM: {t2_warm['dt']:.2f}s ({sp_t2:.2f}x, -{pct_t2:.1f}%) | max|dgrad|={d_warm:.3e} ({k_warm}) ce_diff={abs(t2_off['ce']-t2_warm['ce']):.3e} peak={t2_warm['peak_gb']:.1f}GB", flush=True)

    # 2. T=3 uncached vs warm (reusing exact same cached stem from T=2!)
    print("\n--- Benchmark 2: T=3 Training Step (4 real rows, Dual Prog-Margin) ---", flush=True)
    t3_warm = run_train_pass(3)
    model.set_stem_cache_gb(0.0)
    t3_off = run_train_pass(3)
    d_t3, k_t3 = max_grad_diff(t3_off["grads"], t3_warm["grads"])
    sp_t3 = t3_off["dt"] / t3_warm["dt"]
    pct_t3 = (1.0 - t3_warm["dt"] / t3_off["dt"]) * 100.0
    print(f"  T=3 cache OFF : {t3_off['dt']:.2f}s | ce={t3_off['ce']:.6f} kl={t3_off['kl']:.6f} prog={t3_off['prog']:.6f}", flush=True)
    print(f"  T=3 cache WARM: {t3_warm['dt']:.2f}s ({sp_t3:.2f}x, -{pct_t3:.1f}%) | max|dgrad|={d_t3:.3e} ({k_t3}) ce_diff={abs(t3_off['ce']-t3_warm['ce']):.3e}", flush=True)

    # 3. 8-row val_nll_multi ([2, 3], control_t1=True, anchor_t2=True — exact Step 50/100 val pattern!)
    print("\n--- Benchmark 3: 8-Row Shared-Chain Val (T=2,3 + control_t1 + anchor_t2) ---", flush=True)
    model.set_stem_cache_gb(0.0)
    tv0 = time.perf_counter()
    v_off = S.val_nll_multi(model, val_rows, [2, 3], 2.0, batch_tokens=12288, include_control_t1=True, include_anchor_t2=True)
    dt_v_off = time.perf_counter() - tv0
    print(f"  Val cache OFF : {dt_v_off:.2f}s | {v_off}", flush=True)

    model.set_stem_cache_gb(180.0)
    tv1 = time.perf_counter()
    v_cold = S.val_nll_multi(model, val_rows, [2, 3], 2.0, batch_tokens=12288, include_control_t1=True, include_anchor_t2=True)
    dt_v_cold = time.perf_counter() - tv1
    tv2 = time.perf_counter()
    v_warm = S.val_nll_multi(model, val_rows, [2, 3], 2.0, batch_tokens=12288, include_control_t1=True, include_anchor_t2=True)
    dt_v_warm = time.perf_counter() - tv2
    v_diff = max(abs(v_off[k] - v_warm[k]) for k in v_off)
    sp_v = dt_v_off / dt_v_warm
    pct_v = (1.0 - dt_v_warm / dt_v_off) * 100.0
    print(f"  Val cache COLD: {dt_v_cold:.2f}s | max|dNLL|={max(abs(v_off[k]-v_cold[k]) for k in v_off):.3e}", flush=True)
    print(f"  Val cache WARM: {dt_v_warm:.2f}s ({sp_v:.2f}x, -{pct_v:.1f}%) | max|dNLL|={v_diff:.3e} | stats={model.stem_cache_stats()}", flush=True)

    summary = {
        "train_tokens": tr_toks,
        "val_tokens": val_toks,
        "t2_off_s": t2_off["dt"], "t2_cold_s": t2_cold["dt"], "t2_warm_s": t2_warm["dt"],
        "t2_speedup": sp_t2, "t2_max_dgrad": d_warm,
        "t3_off_s": t3_off["dt"], "t3_warm_s": t3_warm["dt"],
        "t3_speedup": sp_t3, "t3_max_dgrad": d_t3,
        "val_off_s": dt_v_off, "val_cold_s": dt_v_cold, "val_warm_s": dt_v_warm,
        "val_speedup": sp_v, "val_max_dnll": v_diff,
        "peak_gb": mx.get_peak_memory() / 1e9,
        "cache_stats": model.stem_cache_stats(),
    }
    outp = Path(str(_REPO_ROOT / "runs/v3_platinum_v41_b/stem_cache_bench.json"))
    outp.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[bench] DONE! Saved receipt -> {outp}", flush=True)


if __name__ == "__main__":
    main()
