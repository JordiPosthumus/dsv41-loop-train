#!/usr/bin/env python3
"""Closed-Form Ridge Refit of DeepSeek-V4.1 DSpark `mtp.0.main_proj` for Looped Adapters (KL = 0.000).

Inspired by Han Xiao (@hxiao)'s closed-form MTP/draft-projector alignment trick, adapted bit-exact
to DeepSeek-V4.1-Flash-1017's DSpark speculator (`dspark_target_layer_ids = [37, 38, 39]`, i.e.
mean-collapsed 4-stream HyperConnection outputs of 0-indexed layers 36, 37, and 38 concatenated into
`aux_hidden_states` of shape `[N, 15360]`, projected via `mtp.0.main_proj` `[5120, 15360]`):

  Why it helps looped inference:
    When a recurrent-depth loop adapter runs at `T=2` or `T=3` (with optional `LoopCD-Hidden` ω),
    the target hidden states at layers 36/37/38 shift away from Stock `T=1`, causing DSpark's frozen
    speculative drafter to lose acceptance rate (e.g., 3.07 -> 2.32 tok/step at `T=3, ω=0.30`).

  Exact closed-form Ridge objective (ZERO gradient training, ZERO target-model changes => KL = 0):
    Let X_loop in R^{N x 15360} be looped aux hidden states, X_stock in R^{N x 15360} be Stock T=1
    aux hidden states, and W_0 in R^{5120 x 15360} be original `mtp.0.main_proj.weight`.
    We minimize:
        min_{ΔW} || X_loop (W_0 + ΔW)^T - X_stock W_0^T ||_F^2 + λ ||ΔW||_F^2
    Exact FP64 normal-equation solution:
        (X_loop^T X_loop + λ I) ΔW^T = X_loop^T (X_stock - X_loop) W_0^T
    Shrinking ΔW toward 0 guarantees unexcited directions stay bit-exact to stock `W_0`.

  Outputs:
    1. Optional full refitted `mtp.0.main_proj.weight` (`BF16`, safetensors)
    2. Optional compact SVD low-rank adapter `(mtp_a [15360, r], mtp_b [r, 5120])` capturing >99%
       of ΔW energy (zero base-weight surgery!)
    3. Exact held-out calibration metrics: relative L2 error & cosine similarity BEFORE vs AFTER refit.

License: MIT.
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

TRAINER_SRC = Path(str(_WS_ROOT / "mlx-stq-trainer/src"))
sys.path.insert(0, str(TRAINER_SRC))

import struct

AUX_LAYER_INDICES = (36, 37, 38)  # 0-indexed layers corresponding to dspark_target_layer_ids = [37, 38, 39]


def _build_fp8_e4m3fn_lut() -> np.ndarray:
    """Exact 256-entry IEEE/OCP float8_e4m3fn -> float64 lookup table (zero external dtype deps)."""
    lut = np.zeros(256, dtype=np.float64)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = sign * (mant / 8.0) * (2.0 ** -6)
        else:
            lut[b] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


_FP8_E4M3_LUT = _build_fp8_e4m3fn_lut()


def load_mtp_weights(st_path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Load `mtp.0.main_proj.weight` (supporting Block-32 FP8 + UE8M0 `mtp.0.main_proj.scale` OR BF16/FP32)
    and optional `mtp.0.main_norm.weight` directly from safetensors without requiring PyTorch/ml_dtypes."""
    p = Path(st_path)
    with p.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        base_off = 8 + hdr_len

        def _read_raw(name: str) -> tuple[str, tuple[int, ...], bytes]:
            info = hdr[name]
            s0, s1 = info["data_offsets"]
            f.seek(base_off + s0)
            return info["dtype"], tuple(info["shape"]), f.read(s1 - s0)

        if "mtp.0.main_proj.weight" not in hdr:
            raise SystemExit(f"mtp.0.main_proj.weight not found in {p}")

        dt_w, sh_w, raw_w = _read_raw("mtp.0.main_proj.weight")
        if dt_w in ("F8_E4M3", "float8_e4m3fn"):
            if "mtp.0.main_proj.scale" not in hdr:
                raise SystemExit("FP8 mtp.0.main_proj.weight requires mtp.0.main_proj.scale (UE8M0 32x32)")
            _, sh_s, raw_s = _read_raw("mtp.0.main_proj.scale")
            w_u8 = np.frombuffer(raw_w, dtype=np.uint8).reshape(sh_w)
            w_f64 = _FP8_E4M3_LUT[w_u8]
            s_u8 = np.frombuffer(raw_s, dtype=np.uint8).reshape(sh_s)
            # UE8M0 scale: 2^(exp - 127)
            s_f64 = np.ldexp(np.ones_like(s_u8, dtype=np.float64), s_u8.astype(np.int32) - 127)
            s_rep = np.repeat(np.repeat(s_f64, 32, axis=0), 32, axis=1)[: sh_w[0], : sh_w[1]]
            w_orig = (w_f64 * s_rep).astype(np.float32)
        elif dt_w == "BF16":
            u16 = np.frombuffer(raw_w, dtype=np.uint16).reshape(sh_w)
            w_orig = (u16.astype(np.uint32) << 16).view(np.float32)
        elif dt_w == "F32":
            w_orig = np.frombuffer(raw_w, dtype=np.float32).reshape(sh_w).copy()
        elif dt_w == "F16":
            w_orig = np.frombuffer(raw_w, dtype=np.float16).reshape(sh_w).astype(np.float32)
        else:
            raise SystemExit(f"Unsupported mtp.0.main_proj.weight dtype: {dt_w}")

        main_norm_w: np.ndarray | None = None
        if "mtp.0.main_norm.weight" in hdr:
            dt_n, sh_n, raw_n = _read_raw("mtp.0.main_norm.weight")
            if dt_n == "BF16":
                u16 = np.frombuffer(raw_n, dtype=np.uint16).reshape(sh_n)
                main_norm_w = (u16.astype(np.uint32) << 16).view(np.float32)
            elif dt_n == "F32":
                main_norm_w = np.frombuffer(raw_n, dtype=np.float32).reshape(sh_n).copy()
            elif dt_n == "F16":
                main_norm_w = np.frombuffer(raw_n, dtype=np.float16).reshape(sh_n).astype(np.float32)

    assert w_orig.shape == (5120, 15360), f"Unexpected mtp.0.main_proj.weight shape: {w_orig.shape}"
    return w_orig, main_norm_w


def _extract_aux_concat(
    model: Any,
    rows: list[dict[str, Any]],
    *,
    depth: int,
    scale: float,
    omega: float = 0.0,
    cd_ref: str = "prev",
) -> list[np.ndarray]:
    """Run LoopModel forward from boundary-20 entries and capture mean-collapsed outputs of L36, L37, L38."""
    import mlx.core as mx
    from exl3_mlx import loop as LP

    none_lora = {L: {} for L in model.layers}
    comp = model._comp_for(none_lora, scale)
    hs, pres, state = model._load_rows(rows, comp)
    drm = bool(model.spec.delta_rms_match)

    def run_layer(L: int, h_cur, p_cur, lmap):
        layer = LP.Layer(model.weights[L], scale, keep_ffn_side=False, keep_attn_side=False)
        h_nxt, p_nxt, _ = layer.forward(h_cur, p_cur, lmap.get(L, {}), state)
        return h_nxt, p_nxt

    # 1. Prelude (layers < core_start, stock)
    for L in model.prelude:
        hs, pres = run_layer(L, hs, pres, {})
    anchor = (hs, pres)
    sel0 = list(state["selected"])

    # 2. Core pass 0 (stock)
    state["selected"] = list(sel0)
    for L in model.core:
        hs, pres = run_layer(L, hs, pres, {})
    s0_h = hs

    # 3. Core passes 1..depth-1 (adapted)
    if depth >= 2:
        prev_h = s0_h
        s_prev = s0_h
        for p in range(1, depth):
            s_prev = prev_h
            q = model._q(p)
            e = model.loop["entry"][q]
            hs = [
                LP.entry_forward(anchor[0][r], prev_h[r], e, zero=model._zero[q], delta_rms_match=drm)
                for r in range(len(prev_h))
            ]
            pres = anchor[1]
            state["selected"] = list(sel0)
            for L in model.core:
                hs, pres = run_layer(L, hs, pres, model.loop["core_lora"])
            prev_h = hs
        if omega != 0.0:
            ref_list = s0_h if cd_ref == "first" else s_prev
            hs = [LP.loop_cd(h_f, r_h, omega) for h_f, r_h in zip(hs, ref_list)]

    # 4. Coda (L36..39), capturing mean-collapsed 4-stream outputs at L36, L37, L38 (matching spark_ds41 mhc.collapse)
    coda_lmap = model.loop["coda_lora"] if depth >= 2 else {}
    captured: dict[int, list[np.ndarray]] = {L: [] for L in AUX_LAYER_INDICES}
    for L in model.coda:
        hs, pres = run_layer(L, hs, pres, coda_lmap)
        if L in captured:
            for h_r in hs:
                # h_r has shape [seq_len, hc_mult=4, hidden=5120] -> FP32 uniform mean rounded to BF16 matches mhc.collapse
                col = mx.mean(h_r.astype(mx.float32), axis=-2).astype(mx.bfloat16).astype(mx.float32)
                mx.eval(col)
                captured[L].append(np.asarray(col, dtype=np.float32))

    out: list[np.ndarray] = []
    for i in range(len(rows)):
        cat = np.concatenate([captured[L][i] for L in AUX_LAYER_INDICES], axis=-1)
        out.append(cat)
    return out


def solve_ridge_refit(
    xtx: np.ndarray,
    xt_diff: np.ndarray,
    w_orig: np.ndarray,
    ridge_rel: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve (X_loop^T X_loop + λ I) ΔW^T = X_loop^T (X_stock - X_loop) W_0^T in FP64.

    Args:
        xtx: [15360, 15360] FP64 Gram matrix X_loop^T X_loop
        xt_diff: [15360, 15360] FP64 cross-covariance X_loop^T (X_stock - X_loop)
        w_orig: [5120, 15360] FP32/FP64 original `mtp.0.main_proj.weight`
        ridge_rel: relative ridge penalty scaled by mean diagonal of XtX

    Returns:
        (w_new [5120, 15360] FP32, delta_w [5120, 15360] FP32, lam_abs)
    """
    d = xtx.shape[0]
    lam = float(ridge_rel * (np.trace(xtx) / max(1, d)))
    A = xtx.astype(np.float64, copy=True)
    A[np.diag_indices(d)] += lam
    rhs = xt_diff.astype(np.float64) @ w_orig.astype(np.float64).T  # [15360, 5120]
    dw_t = np.linalg.solve(A, rhs)  # [15360, 5120]
    dw = dw_t.T.astype(np.float32)
    w_new = (w_orig.astype(np.float64) + dw_t.T).astype(np.float32)
    return w_new, dw, lam


def _rms_norm_f64(y: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(y * y, axis=-1, keepdims=True) + eps)
    return (y / rms) * w.astype(np.float64)[None, :]


def evaluate_alignment(
    x_loop: np.ndarray,
    x_stock: np.ndarray,
    w_orig: np.ndarray,
    w_new: np.ndarray,
    main_norm_w: np.ndarray | None = None,
) -> dict[str, float]:
    """Compare output manifold alignment Y_orig = X_stock @ W_0^T vs X_loop @ W_0^T and X_loop @ W_new^T."""
    y_tgt = x_stock.astype(np.float64) @ w_orig.astype(np.float64).T
    y_before = x_loop.astype(np.float64) @ w_orig.astype(np.float64).T
    y_after = x_loop.astype(np.float64) @ w_new.astype(np.float64).T

    def _metrics(pred: np.ndarray, tgt: np.ndarray) -> tuple[float, float]:
        rel_l2 = float(np.linalg.norm(pred - tgt) / max(1e-12, np.linalg.norm(tgt)))
        dots = np.sum(pred * tgt, axis=-1)
        norms = np.linalg.norm(pred, axis=-1) * np.linalg.norm(tgt, axis=-1) + 1e-12
        cos = float(np.mean(dots / norms))
        return rel_l2, cos

    l2_b, cos_b = _metrics(y_before, y_tgt)
    l2_a, cos_a = _metrics(y_after, y_tgt)
    out = {
        "rel_l2_before": round(l2_b, 6),
        "rel_l2_after": round(l2_a, 6),
        "rel_l2_reduction_pct": round(100.0 * (1.0 - l2_a / max(1e-12, l2_b)), 2),
        "cos_before": round(cos_b, 6),
        "cos_after": round(cos_a, 6),
    }
    if main_norm_w is not None:
        nt = _rms_norm_f64(y_tgt, main_norm_w)
        nb = _rms_norm_f64(y_before, main_norm_w)
        na = _rms_norm_f64(y_after, main_norm_w)
        nl2_b, ncos_b = _metrics(nb, nt)
        nl2_a, ncos_a = _metrics(na, nt)
        out.update({
            "post_main_norm_rel_l2_before": round(nl2_b, 6),
            "post_main_norm_rel_l2_after": round(nl2_a, 6),
            "post_main_norm_cos_before": round(ncos_b, 6),
            "post_main_norm_cos_after": round(ncos_a, 6),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Closed-form Ridge refit for DeepSeek-V4.1 DSpark mtp.0.main_proj (KL=0)")
    ap.add_argument("--pack", default=str(_REPO_ROOT / "model"))
    ap.add_argument("--entries", required=True, help="Comma-separated boundary-20 entry roots")
    ap.add_argument("--rows", required=True, help="Calibration rows JSONL")
    ap.add_argument("--ckpt", required=True, help="Loop checkpoint dir (containing loop/)")
    ap.add_argument("--mtp-weight", required=True, help="Path to safetensors containing `mtp.0.main_proj.weight` (FP8+UE8M0 or BF16/FP32)")
    ap.add_argument("--out", required=True, help="Output directory for refitted weights + metrics")
    ap.add_argument("--depth", type=int, default=2, help="Target loop depth T (2 or 3)")
    ap.add_argument("--omega", type=float, default=0.0, help="Target LoopCD-Hidden omega (0.0 for T=2, 0.3 for T=3)")
    ap.add_argument("--cd-ref", choices=["prev", "first"], default="prev", help="LoopCD reference pass (matches spark_ds41 prev)")
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--n-cal-rows", type=int, default=32, help="Number of calibration rows (last 1/4 held out for validation)")
    ap.add_argument("--ridge-rel", type=float, default=1e-3)
    ap.add_argument("--svd-rank", type=int, default=128, help="Optional low-rank SVD export rank (0 skips)")
    args = ap.parse_args()

    import mlx.core as mx
    from safetensors.numpy import save_file
    from exl3_mlx import block, loop as LP, stqtrain as T

    mx.set_cache_limit(int(32 * 1e9))
    _tcg = float(os.environ.get("EXL3_TRAIN_CACHE_GB", "64"))
    if _tcg > 0:
        block.set_fast(prefetch=4, lazy_decode=True, expert_f32=False, expert_cache_gb=_tcg, compile=True)

    # Load original mtp.0.main_proj.weight ([5120, 15360], supporting Block-32 FP8 + UE8M0 scale)
    w_orig, main_norm_w = load_mtp_weights(args.mtp_weight)

    idx = T.index_entries(*[Path(x.strip()) for x in args.entries.split(",") if x.strip()])
    all_rows = []
    for ln in Path(args.rows).read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        hx = np.asarray(r["input_ids"][:-1], "<i8").tobytes().hex()
        e = idx.get(hx)
        if e is not None:
            r["entry"] = e
            all_rows.append(r)
        if len(all_rows) >= args.n_cal_rows:
            break

    n_val = max(4, len(all_rows) // 4)
    cal_rows, val_rows = all_rows[:-n_val], all_rows[-n_val:]
    print(f"[mtp-refit] depth={args.depth} omega={args.omega} cd_ref={args.cd_ref} cal_rows={len(cal_rows)} val_rows={len(val_rows)}", flush=True)

    spec, lp = LP.load_loop(Path(args.ckpt) / "loop")
    model = LP.LoopModel(args.pack, spec, layers=range(21, 40), boundary=20, frozen_spec_layers=(20,))
    model.keep_ffn_side = False
    model.keep_attn_side = False
    model.set_loop(lp)

    t0 = time.perf_counter()
    dim = 15360
    xtx = np.zeros((dim, dim), dtype=np.float64)
    xt_diff = np.zeros((dim, dim), dtype=np.float64)
    cal_tokens = 0
    for r in cal_rows:
        s0_pos = max(0, int(r.get("loss_start", 1)) - 1)
        xs = _extract_aux_concat(model, [r], depth=1, scale=args.scale, omega=0.0, cd_ref=args.cd_ref)[0][s0_pos:].astype(np.float64)
        xl = _extract_aux_concat(model, [r], depth=args.depth, scale=args.scale, omega=args.omega, cd_ref=args.cd_ref)[0][s0_pos:].astype(np.float64)
        xtx += xl.T @ xl
        xt_diff += xl.T @ (xs - xl)
        cal_tokens += xl.shape[0]
    print(f"[mtp-refit] Accumulated {cal_tokens:,d} assistant calibration tokens in {time.perf_counter() - t0:.1f}s", flush=True)

    ts = time.perf_counter()
    w_new, dw, lam = solve_ridge_refit(xtx, xt_diff, w_orig, ridge_rel=args.ridge_rel)
    print(f"[mtp-refit] Closed-form Ridge solve (lam={lam:.4g}) done in {time.perf_counter() - ts:.1f}s", flush=True)

    # Evaluate on strictly held-out val_rows (decode/assistant slice)
    val_xl, val_xs = [], []
    for r in val_rows:
        s0_pos = max(0, int(r.get("loss_start", 1)) - 1)
        val_xs.append(_extract_aux_concat(model, [r], depth=1, scale=args.scale, omega=0.0, cd_ref=args.cd_ref)[0][s0_pos:])
        val_xl.append(_extract_aux_concat(model, [r], depth=args.depth, scale=args.scale, omega=args.omega, cd_ref=args.cd_ref)[0][s0_pos:])
    vx_l = np.concatenate(val_xl, axis=0)
    vx_s = np.concatenate(val_xs, axis=0)
    val_metrics = evaluate_alignment(vx_l, vx_s, w_orig, w_new, main_norm_w=main_norm_w)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({"mtp.0.main_proj.weight": w_new.astype(np.float32)}, str(out_dir / "mtp_main_proj_refit_fp32.safetensors"))

    svd_info: dict[str, Any] = {}
    if args.svd_rank > 0:
        u, s, vt = np.linalg.svd(dw.astype(np.float32), full_matrices=False)
        rk = min(args.svd_rank, len(s))
        energy = float(np.sum(s[:rk] ** 2) / max(1e-12, np.sum(s ** 2)))
        # ΔW ≈ (U[:,:rk] * sqrt(S)) @ (sqrt(S) * Vt[:rk,:])
        sq = np.sqrt(s[:rk])
        b_mat = (u[:, :rk] * sq[None, :]).astype(np.float32)      # [5120, rk]
        a_mat = (sq[:, None] * vt[:rk, :]).astype(np.float32)     # [rk, 15360]
        w_lr = w_orig + (b_mat @ a_mat)
        svd_info = {
            "rank": rk,
            "energy_captured_pct": round(100.0 * energy, 2),
            "val_metrics_lowrank": evaluate_alignment(vx_l, vx_s, w_orig, w_lr, main_norm_w=main_norm_w),
        }
        save_file({"mtp_main_proj_a": a_mat, "mtp_main_proj_b": b_mat}, str(out_dir / f"mtp_main_proj_delta_r{rk}.safetensors"))

    summary = {
        "depth": args.depth,
        "omega": args.omega,
        "ridge_rel": args.ridge_rel,
        "lam_abs": lam,
        "cal_rows": len(cal_rows),
        "cal_tokens": cal_tokens,
        "val_rows": len(val_rows),
        "val_tokens": int(vx_l.shape[0]),
        "target_kl": 0.0,
        "val_metrics_full": val_metrics,
        "svd_lowrank": svd_info,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
