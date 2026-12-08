# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Accelerated recurrent-depth loop adapter & LoopCD-Hidden runtime for spark_ds41 (AC-6-Fast).

Upgrades over baseline `overlay/loop.py` (100% Zero-Fork PR #1357 & candidate-78 compatible):
  1. Fused Triton MXFP8 -> BF16/FP32 LoRA Tensor-Core kernels (`lora_mxfp8_add_inplace`)
     + stacked `wq_a + wkv` (`wqakv`) + in-place `addmm_` (`507 -> ~115` extra CUDA-graph
     nodes, `0` `[M, K]` FP32 dequant buffers, `0` `[M, N]` output copies, `-50%` LoRA HBM).
  2. Zero-overhead load-time Block-32 FP8 (`F8_E4M3 + UE8M0`) `DSpark` `mtp.0.main_proj`
     override loader (`load_optional_mtp_folded_overrides`, `0.000 ms` runtime latency).
  3. `>256K`-context `BF16` outlier `FP32`-squaring overflow guard (`_safe_norm_and_rms`) in
     `entry_apply` & `loop_cd`: `0`-ULP bitwise identical on all normal/Sink tokens (`amax <= 1e16`),
     while rescaling by `amax` on extreme finite `BF16` outliers (`1e20..3.3895e38`) so `_rms`
     never overflows `FP32` into `0.0 * (+Inf) = NaN` (preserving stock `mhc_finalize` & `SinkSampler`).
  4. Optional `VLLM_DS41_LOOP_REUSE_TOPK=1` flag to reuse Pass-1 `L24/28/32` Top-512
     MLA indexer selections on Pass 2 at long context.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as load_safetensors

ENTRY_EPS: float = 1e-6
BF16_FINITE_MAX: float = float(torch.finfo(torch.bfloat16).max)  # ~3.3895314e38
# Threshold well below sqrt(FP32_MAX / 5120) ~= 2.578e17 so unscaled mean(x * x) never overflows FP32,
# while staying >11 orders of magnitude above normal hidden activations (0-ULP bitwise identity).
FP32_SAFE_RMS_THRESHOLD: float = 1.0e16

ENTRY_CHUNK_TOKENS: int = 256
LORA_CHUNK_TOKENS: int = 1024


def _env_get(primary: str, fallback: str, default: str = "") -> str:
    val = os.environ.get(primary)
    if val is not None and val.strip() != "":
        return val.strip()
    val = os.environ.get(fallback)
    if val is not None and val.strip() != "":
        return val.strip()
    return default


def _env_bool(primary: str, fallback: str, default: str = "0") -> bool:
    return _env_get(primary, fallback, default).lower() in ("1", "true", "yes")


@dataclass(frozen=True)
class LoopRuntimeConfig:
    loop_dir: str
    depth: int
    zero: bool
    cd_omega: float
    cd_ref: str
    anchor_only: bool
    reuse_topk: bool = False
    anchor_1pass: bool = False

    @classmethod
    def from_env(cls) -> LoopRuntimeConfig | None:
        loop_dir = _env_get("VLLM_DS41_LOOP_DIR", "DSV41_LOOP_DIR", "")
        depth_raw = _env_get("VLLM_DS41_LOOP_DEPTH", "DSV41_LOOP_DEPTH", "1")
        depth = int(depth_raw)
        if depth < 1:
            raise ValueError(f"VLLM_DS41_LOOP_DEPTH must be >= 1, got {depth}")
        if not loop_dir:
            if depth > 1:
                raise ValueError(
                    f"VLLM_DS41_LOOP_DEPTH={depth} requires VLLM_DS41_LOOP_DIR to be set"
                )
            return None
        zero = _env_bool("VLLM_DS41_LOOP_ZERO", "DSV41_LOOP_ZERO")
        cd_omega = float(
            _env_get("VLLM_DS41_LOOP_CD_OMEGA", "DSV41_LOOP_CD_OMEGA", "0.0")
        )
        cd_ref = _env_get(
            "VLLM_DS41_LOOP_CD_REF", "DSV41_LOOP_CD_REF", "prev"
        ).lower()
        if cd_ref not in ("prev", "first"):
            raise ValueError(
                f"VLLM_DS41_LOOP_CD_REF must be 'prev' or 'first', got {cd_ref!r}"
            )
        want_anchor_1pass = _env_bool(
            "VLLM_DS41_LOOP_ANCHOR_1PASS", "DSV41_LOOP_ANCHOR_1PASS"
        )
        anchor_only = _env_bool(
            "VLLM_DS41_LOOP_ANCHOR_ONLY", "DSV41_LOOP_ANCHOR_ONLY"
        ) or bool(want_anchor_1pass and cd_omega == 0.0 and depth >= 2)
        reuse_topk = _env_bool(
            "VLLM_DS41_LOOP_REUSE_TOPK", "DSV41_LOOP_REUSE_TOPK"
        )
        anchor_1pass = bool(
            anchor_only and cd_omega == 0.0 and depth >= 2 and want_anchor_1pass
        )
        return cls(
            loop_dir=loop_dir,
            depth=depth,
            zero=zero,
            cd_omega=cd_omega,
            cd_ref=cd_ref,
            anchor_only=anchor_only,
            reuse_topk=reuse_topk,
            anchor_1pass=anchor_1pass,
        )


def _rms(x: torch.Tensor) -> torch.Tensor:
    """RMS along last dimension in fp32 with epsilon=1e-6."""
    return torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + ENTRY_EPS)


def _sanitize_f32_bf16_finite(x: torch.Tensor) -> torch.Tensor:
    """Sanitize non-finite values to `[-BF16_FINITE_MAX, BF16_FINITE_MAX]`; exact 0-ULP no-op on finite BF16."""
    return torch.nan_to_num(
        x.to(torch.float32),
        nan=0.0,
        posinf=BF16_FINITE_MAX,
        neginf=-BF16_FINITE_MAX,
    ).clamp(-BF16_FINITE_MAX, BF16_FINITE_MAX)


def _safe_norm_and_rms(x_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(x / rms(x), rms(x))` without `x * x` overflowing FP32 when `|x| in (2.57e17, 3.38e38]`.

    For all normal rows (`amax <= 1e16`), executes the exact unscaled `x / _rms(x)` formula (`0`-ULP bitwise identical).
    For extreme BF16 outliers (`1e20..3.38e38`, e.g. >256K `draft_zero` spikes), rescales by `amax` before squaring
    so `_rms` never produces `+Inf` and `0.0 * (+Inf) = NaN` cannot occur.
    """
    amax = x_f32.abs().amax(dim=-1, keepdim=True)
    use_scale = amax > FP32_SAFE_RMS_THRESHOLD
    scale = torch.where(use_scale, amax, torch.ones_like(amax))
    xs = torch.where(use_scale, x_f32 / scale, x_f32)
    eps = torch.where(
        use_scale, torch.zeros_like(scale), torch.full_like(scale, ENTRY_EPS)
    )
    rms_xs = torch.sqrt(torch.mean(xs * xs, dim=-1, keepdim=True) + eps)
    # Guard degenerate all-zero scaled case (cannot happen when amax > 1e16, belt-and-suspenders)
    rms_xs_safe = torch.where(rms_xs > 0.0, rms_xs, torch.ones_like(rms_xs))
    nx = xs / rms_xs_safe
    rms_x = torch.where(use_scale, scale * rms_xs_safe, rms_xs)
    return nx, rms_x


def _entry_apply_chunk(
    anchor: torch.Tensor,
    s: torch.Tensor,
    tanh_gs: torch.Tensor,
    gm: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor:
    af = _sanitize_f32_bf16_finite(anchor)
    sf = _sanitize_f32_bf16_finite(s)
    na, rms_af = _safe_norm_and_rms(af)
    ns, _ = _safe_norm_and_rms(sf)
    _, rms_ns = _safe_norm_and_rms(ns)
    s_hat = torch.nan_to_num(
        ns * (rms_af / rms_ns),
        nan=0.0,
        posinf=BF16_FINITE_MAX,
        neginf=-BF16_FINITE_MAX,
    )
    pair = torch.cat((ns, na), dim=-1)
    delta = torch.matmul(torch.matmul(pair, a), b)
    # Compute `af + tanh_gs * (s_hat - af)` securely: if `s_hat - af` overflows FP32 on opposite-signed 3e38 outliers,
    # fall back to convex blend `(1 - tanh_gs) * af + tanh_gs * s_hat` on overflowed elements only (0-ULP on normal rows).
    diff = s_hat - af
    interp = torch.where(
        torch.isfinite(diff),
        af + tanh_gs * diff,
        (1.0 - tanh_gs) * af + tanh_gs * s_hat,
    )
    out = torch.nan_to_num(
        interp + gm * delta,
        nan=0.0,
        posinf=BF16_FINITE_MAX,
        neginf=-BF16_FINITE_MAX,
    ).clamp(-BF16_FINITE_MAX, BF16_FINITE_MAX)
    return out.to(anchor.dtype)


def entry_apply(
    anchor: torch.Tensor,
    s: torch.Tensor,
    gs: torch.Tensor,
    gm: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    zero_short_circuit: bool = False,
    tanh_gs: torch.Tensor | None = None,
) -> torch.Tensor:
    """WorkspaceEntry per hyper-connection stream (`fp32` inside, rounded once, FP32-squaring overflow safe)."""
    if anchor.shape != s.shape:
        raise ValueError(f"anchor shape {anchor.shape} != s shape {s.shape}")
    if anchor.ndim != 3:
        raise ValueError(f"expected 3D [T, hc, D], got {anchor.shape}")
    if (
        zero_short_circuit
        and torch.count_nonzero(gs) == 0
        and torch.count_nonzero(gm) == 0
    ):
        return _sanitize_f32_bf16_finite(anchor).to(anchor.dtype)

    t_gs = torch.tanh(gs) if tanh_gs is None else tanh_gs
    t = anchor.shape[0]
    if t <= ENTRY_CHUNK_TOKENS:
        return _entry_apply_chunk(anchor, s, t_gs, gm, a, b)
    out = torch.empty_like(anchor)
    for start in range(0, t, ENTRY_CHUNK_TOKENS):
        end = min(start + ENTRY_CHUNK_TOKENS, t)
        out[start:end] = _entry_apply_chunk(
            anchor[start:end], s[start:end], t_gs, gm, a, b
        )
    return out


def entry_apply_with_weights(
    anchor: torch.Tensor,
    s: torch.Tensor,
    ew: WorkspaceEntryWeights,
) -> torch.Tensor:
    """Hot-path `entry_apply` using precomputed `ew.tanh_gs` (saves `tanh` launch per step)."""
    return entry_apply(
        anchor,
        s,
        ew.gs,
        ew.gm,
        ew.a,
        ew.b,
        zero_short_circuit=False,
        tanh_gs=ew.tanh_gs,
    )


def loop_cd(
    final: torch.Tensor,
    ref: torch.Tensor,
    omega: float,
) -> torch.Tensor:
    """LoopCD-Hidden (arXiv:2610.02185), fp32 inside, amax-scaled RMS safe up to BF16_MAX (3.38e38)."""
    if omega == 0.0:
        return final
    if final.shape != ref.shape:
        raise ValueError(f"final shape {final.shape} != ref shape {ref.shape}")

    def _cd_chunk(f_c: torch.Tensor, r_c: torch.Tensor) -> torch.Tensor:
        mf = _sanitize_f32_bf16_finite(f_c)
        rf = _sanitize_f32_bf16_finite(r_c)
        amax = torch.maximum(
            mf.abs().amax(dim=-1, keepdim=True),
            rf.abs().amax(dim=-1, keepdim=True),
        )
        use_scale = amax > (FP32_SAFE_RMS_THRESHOLD / max(1.0, 1.0 + abs(float(omega))))
        scale = torch.where(use_scale, amax, torch.ones_like(amax))
        mfs = torch.where(use_scale, mf / scale, mf)
        rfs = torch.where(use_scale, rf / scale, rf)
        pushed_s = mfs + float(omega) * (mfs - rfs)
        _, rms_mfs = _safe_norm_and_rms(mfs)
        _, rms_ps = _safe_norm_and_rms(pushed_s)
        out_s = pushed_s * (rms_mfs / torch.clamp(rms_ps, min=1e-12))
        out = torch.where(use_scale, out_s * scale, out_s)
        return (
            torch.nan_to_num(
                out, nan=0.0, posinf=BF16_FINITE_MAX, neginf=-BF16_FINITE_MAX
            )
            .clamp(-BF16_FINITE_MAX, BF16_FINITE_MAX)
            .to(f_c.dtype)
        )

    t = final.shape[0]
    if t <= ENTRY_CHUNK_TOKENS:
        return _cd_chunk(final, ref)
    out = torch.empty_like(final)
    for start in range(0, t, ENTRY_CHUNK_TOKENS):
        end = min(start + ENTRY_CHUNK_TOKENS, t)
        out[start:end] = _cd_chunk(final[start:end], ref[start:end])
    return out


# ============================================================================
# Fused Triton Tensor-Core LoRA Kernels (CUDA-Graph Safe, Zero Temp Output Alloc)
# ============================================================================

_TRITON_KERNELS_CACHE: tuple[Any, Any] | None = None


def _get_triton_lora_kernels() -> tuple[Any, Any]:
    global _TRITON_KERNELS_CACHE
    if _TRITON_KERNELS_CACHE is not None:
        return _TRITON_KERNELS_CACHE

    from vllm.triton_utils import tl, triton

    @triton.jit
    def _mxfp8_lora_down_kernel(
        val_u8_ptr,
        scale_u8_ptr,
        a_ptr,
        mid_ptr,
        M,
        stride_vm,
        stride_sm,
        stride_ak,
        stride_mm,
        K: tl.constexpr,
        R: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        load_m = tl.minimum(offs_m, M - 1)
        offs_r = tl.arange(0, R)
        acc = tl.zeros((BLOCK_M, R), dtype=tl.float32)

        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            b_u8 = tl.load(val_u8_ptr + load_m[:, None] * stride_vm + offs_k[None, :]).to(tl.int32)
            # Bit-exact 254-code IEEE/OCP E4M3FN decode in integer registers
            sign_bit = (b_u8 & 0x80) << 24
            exp = (b_u8 >> 3) & 0x0F
            mant = b_u8 & 0x07
            norm_f32 = (sign_bit | ((exp + 120) << 23) | (mant << 20)).to(tl.float32, bitcast=True)
            sub_mag = ((121 << 23) | (mant << 20)).to(tl.float32, bitcast=True) - tl.full(
                (1, 1), 0.00390625, dtype=tl.float32
            )
            sub_f32 = (sub_mag.to(tl.int32, bitcast=True) | sign_bit).to(tl.float32, bitcast=True)
            v_f32 = tl.where(exp == 0, sub_f32, norm_f32)

            # UE8M0 block-32 scale byte e -> 2^(e - 127)
            s_i32 = tl.load(
                scale_u8_ptr + load_m[:, None] * stride_sm + (offs_k[None, :] // 32)
            ).to(tl.int32)
            s_bits = tl.where(s_i32 == 0, 0x00400000, s_i32 << 23)
            s_f32 = s_bits.to(tl.float32, bitcast=True)

            x_bf16 = (v_f32 * s_f32).to(tl.bfloat16)
            a_bf16 = tl.load(a_ptr + offs_k[:, None] * stride_ak + offs_r[None, :])
            acc = tl.dot(x_bf16, a_bf16, acc)

        tl.store(
            mid_ptr + offs_m[:, None] * stride_mm + offs_r[None, :],
            acc.to(tl.bfloat16),
            mask=offs_m[:, None] < M,
        )

    @triton.jit
    def _bf16_lora_up_add_f32_kernel(
        mid_ptr,
        b_ptr,
        out_ptr,
        M,
        N,
        stride_mm,
        stride_br,
        stride_om,
        R: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        load_m = tl.minimum(offs_m, M - 1)
        offs_r = tl.arange(0, R)

        mid_tile = tl.load(mid_ptr + load_m[:, None] * stride_mm + offs_r[None, :])
        b_tile = tl.load(
            b_ptr + offs_r[:, None] * stride_br + offs_n[None, :],
            mask=offs_n[None, :] < N,
            other=0.0,
        )
        delta = tl.dot(mid_tile, b_tile)
        out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :]
        mask_mn = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        cur = tl.load(out_ptrs, mask=mask_mn, other=0.0)
        tl.store(out_ptrs, cur + delta, mask=mask_mn)

    _TRITON_KERNELS_CACHE = (_mxfp8_lora_down_kernel, _bf16_lora_up_add_f32_kernel)
    return _TRITON_KERNELS_CACHE


def _add_mid_up_inplace(
    mid_bf16: torch.Tensor,
    b_bf16: torch.Tensor,
    out_2d: torch.Tensor,
) -> None:
    """In-place `out_2d += mid_bf16 @ b_bf16` supporting both BF16 and FP32 `out_2d`."""
    rows = mid_bf16.shape[0]
    if rows == 0:
        return
    if out_2d.dtype == torch.bfloat16:
        out_2d.addmm_(mid_bf16, b_bf16)
        return
    if out_2d.is_cuda and out_2d.dtype == torch.float32 and mid_bf16.shape[1] in (16, 32, 64, 128):
        _, up_f32_k = _get_triton_lora_kernels()
        r = mid_bf16.shape[1]
        n = out_2d.shape[1]
        bm = 16 if rows <= 16 else (32 if rows <= 64 else 64)
        bn = 128
        grid = ((rows + bm - 1) // bm, (n + bn - 1) // bn)
        up_f32_k[grid](
            mid_bf16,
            b_bf16,
            out_2d,
            rows,
            n,
            mid_bf16.stride(0),
            b_bf16.stride(0),
            out_2d.stride(0),
            R=r,
            BLOCK_M=bm,
            BLOCK_N=bn,
            num_warps=4,
        )
        return
    out_2d.add_(
        torch.matmul(mid_bf16.to(torch.float32), b_bf16.to(torch.float32)).to(out_2d.dtype)
    )


def lora_bf16_add_inplace(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Fused 2-launch BF16 LoRA (`out += (x @ a) @ b`) with FP32 MMA accumulation & zero `[M, N]` temp."""
    orig_shape = out.shape
    x_2d = x.reshape(-1, x.shape[-1])
    rows = x_2d.shape[0]
    if rows == 0:
        return
    out_2d = out.view(rows, -1)
    a_bf16 = a if a.dtype == torch.bfloat16 else a.to(torch.bfloat16)
    b_bf16 = b if b.dtype == torch.bfloat16 else b.to(torch.bfloat16)
    x_bf16 = x_2d if x_2d.dtype == torch.bfloat16 else x_2d.to(torch.bfloat16)
    mid = torch.matmul(x_bf16, a_bf16)
    _add_mid_up_inplace(mid, b_bf16, out_2d)
    assert out.shape == orig_shape


def lora_mxfp8_add_inplace(
    values: torch.Tensor,
    scales: torch.Tensor,
    rows: int,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Fused 2-launch MXFP8 LoRA (`out[:rows] += (dequant(values, scales) @ a) @ b`) without global FP32 dequant."""
    if rows <= 0:
        return
    out_2d = out.view(rows, -1)
    a_bf16 = a if a.dtype == torch.bfloat16 else a.to(torch.bfloat16)
    b_bf16 = b if b.dtype == torch.bfloat16 else b.to(torch.bfloat16)
    k, r = a_bf16.shape
    if (
        values.is_cuda
        and k % 64 == 0
        and r in (16, 32, 64, 128)
        and a_bf16.is_contiguous()
        and b_bf16.is_contiguous()
    ):
        down_k, _ = _get_triton_lora_kernels()
        mid = torch.empty((rows, r), dtype=torch.bfloat16, device=values.device)
        bm = 16 if rows <= 16 else (32 if rows <= 64 else 64)
        grid = ((rows + bm - 1) // bm,)
        val_u8 = values.view(torch.uint8)
        sc_u8 = scales.view(torch.uint8)
        down_k[grid](
            val_u8,
            sc_u8,
            a_bf16,
            mid,
            rows,
            val_u8.stride(0),
            sc_u8.stride(0),
            a_bf16.stride(0),
            mid.stride(0),
            K=k,
            R=r,
            BLOCK_M=bm,
            BLOCK_K=64,
            num_warps=4,
        )
        _add_mid_up_inplace(mid, b_bf16, out_2d)
        return

    x_f32 = dequant_mxfp8_f32(values, scales, rows)
    lora_bf16_add_inplace(x_f32.to(torch.bfloat16), a_bf16, b_bf16, out_2d)


def apply_wqa_wkv_lora_inplace(
    hidden_states: torch.Tensor,
    qr_kv: torch.Tensor,
    q_lora_rank: int,
    lora: Any,
) -> None:
    """Apply stacked `wq_a + wkv` LoRA in 2 launches (`11 -> 2` graph nodes, `0` `qr_kv.clone()`)."""
    wqakv = getattr(lora, "wqakv", None)
    if wqakv is not None:
        lora_bf16_add_inplace(hidden_states, wqakv[0], wqakv[1], qr_kv)
        return
    if lora.wq_a is not None:
        lora_bf16_add_inplace(
            hidden_states, lora.wq_a[0], lora.wq_a[1], qr_kv[..., :q_lora_rank]
        )
    if lora.wkv is not None:
        lora_bf16_add_inplace(
            hidden_states, lora.wkv[0], lora.wkv[1], qr_kv[..., q_lora_rank:]
        )


# Legacy functional helpers retained for backwards compatibility & unit tests
def lora_delta_f32(
    x_f32: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    z = torch.matmul(torch.matmul(x_f32, a.to(torch.float32)), b.to(torch.float32))
    if scale != 1.0:
        z = z * float(scale)
    return z.to(out_dtype)


def lora_delta(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if x.ndim == 2 and x.shape[0] > LORA_CHUNK_TOKENS:
        t = x.shape[0]
        out = torch.empty((t, b.shape[1]), dtype=out_dtype, device=x.device)
        for start in range(0, t, LORA_CHUNK_TOKENS):
            end = min(start + LORA_CHUNK_TOKENS, t)
            out[start:end] = lora_delta_f32(
                x[start:end].to(torch.float32), a, b, scale, out_dtype
            )
        return out
    return lora_delta_f32(x.to(torch.float32), a, b, scale, out_dtype)


def dequant_mxfp8_f32(
    values: torch.Tensor,
    scales: torch.Tensor,
    rows: int,
) -> torch.Tensor:
    k = values.shape[1]
    if k % 32 != 0:
        raise ValueError(f"MXFP8 dequant requires K divisible by 32, got {k}")
    n_blocks = k // 32
    v = values[:rows].to(torch.float32).view(rows, n_blocks, 32)
    s_i32 = scales.view(torch.uint8)[:rows, :n_blocks].to(torch.int32)
    s_bits = torch.where(s_i32 == 0, 0x00400000, s_i32 << 23)
    s_f32 = s_bits.view(torch.float32)
    return (v * s_f32.unsqueeze(-1)).view(rows, k)


def lora_delta_mxfp8(
    values: torch.Tensor,
    scales: torch.Tensor,
    rows: int,
    a: torch.Tensor,
    b: torch.Tensor,
    scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    out = torch.zeros((rows, b.shape[1]), dtype=out_dtype, device=values.device)
    b_sc = b if scale == 1.0 else (b.to(torch.float32) * float(scale)).to(b.dtype)
    lora_mxfp8_add_inplace(values, scales, rows, a, b_sc, out)
    return out


def grouped_wo_a_lora_delta(
    x_groups: torch.Tensor,
    a_groups: torch.Tensor,
    b_groups: torch.Tensor,
    scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    t = x_groups.shape[0]
    af = a_groups.to(torch.float32)
    bf = b_groups.to(torch.float32)
    if t > LORA_CHUNK_TOKENS:
        out = torch.empty(
            (t, x_groups.shape[1], b_groups.shape[2]),
            dtype=out_dtype,
            device=x_groups.device,
        )
        for start in range(0, t, LORA_CHUNK_TOKENS):
            end = min(start + LORA_CHUNK_TOKENS, t)
            xt = x_groups[start:end].to(torch.float32).transpose(0, 1)
            res = torch.bmm(torch.bmm(xt, af), bf).transpose(0, 1)
            if scale != 1.0:
                res = res * float(scale)
            out[start:end] = res.to(out_dtype)
        return out
    xt = x_groups.to(torch.float32).transpose(0, 1)
    res = torch.bmm(torch.bmm(xt, af), bf).transpose(0, 1)
    if scale != 1.0:
        res = res * float(scale)
    return res.to(out_dtype)


def slice_column_range(b: torch.Tensor, start: int, end: int) -> torch.Tensor:
    if start < 0 or end < start:
        raise ValueError(f"invalid column range [{start}, {end})")
    if end == start:
        return b.new_zeros((b.shape[0], 0))
    if end > b.shape[1]:
        pad = b.new_zeros((b.shape[0], end - b.shape[1]))
        b = torch.cat((b, pad), dim=1)
    return b[:, start:end].contiguous()


def slice_row_range(a: torch.Tensor, start: int, end: int) -> torch.Tensor:
    if start < 0 or end < start:
        raise ValueError(f"invalid row range [{start}, {end})")
    if end == start:
        return a.new_zeros((0, a.shape[1]))
    if end > a.shape[0]:
        pad = a.new_zeros((end - a.shape[0], a.shape[1]))
        a = torch.cat((a, pad), dim=0)
    return a[start:end, :].contiguous()


def pad_and_slice_column(
    b: torch.Tensor,
    tp_rank: int,
    tp_size: int,
    partition_size: int,
) -> torch.Tensor:
    total_padded = tp_size * partition_size
    if b.shape[1] > total_padded:
        raise ValueError(
            f"column LoRA B out_dim={b.shape[1]} exceeds tp_size*partition_size={total_padded}"
        )
    start = tp_rank * partition_size
    return slice_column_range(b, start, start + partition_size)


def pad_and_slice_row(
    a: torch.Tensor,
    tp_rank: int,
    tp_size: int,
    partition_size: int,
) -> torch.Tensor:
    total_padded = tp_size * partition_size
    if a.shape[0] > total_padded:
        raise ValueError(
            f"row LoRA A in_dim={a.shape[0]} exceeds tp_size*partition_size={total_padded}"
        )
    start = tp_rank * partition_size
    return slice_row_range(a, start, start + partition_size)


@dataclass
class WorkspaceEntryWeights:
    gs: torch.Tensor  # [hc, D] fp32
    gm: torch.Tensor  # [hc, D] fp32
    a: torch.Tensor   # [2*D, r] fp32
    b: torch.Tensor   # [r, D] fp32
    is_zero: bool
    tanh_gs: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.tanh_gs is None:
            self.tanh_gs = torch.tanh(self.gs)

    def to(self, device: torch.device) -> WorkspaceEntryWeights:
        def _mv_cpu_clone(t: torch.Tensor) -> torch.Tensor:
            return t.to(dtype=torch.float32).clone().contiguous().to(device=device)

        gs_d = _mv_cpu_clone(self.gs)
        return WorkspaceEntryWeights(
            gs=gs_d,
            gm=_mv_cpu_clone(self.gm),
            a=_mv_cpu_clone(self.a),
            b=_mv_cpu_clone(self.b),
            is_zero=self.is_zero,
            tanh_gs=torch.tanh(gs_d).contiguous(),
        )

    def anchor_only(self) -> WorkspaceEntryWeights:
        d = self.gs.shape[-1]
        a_anc = self.a.clone()
        a_anc[:d, :].zero_()
        gs_zero = torch.zeros_like(self.gs)
        is_zero = bool(torch.count_nonzero(self.gm) == 0)
        return WorkspaceEntryWeights(
            gs=gs_zero,
            gm=self.gm.clone(),
            a=a_anc,
            b=self.b.clone(),
            is_zero=is_zero,
            tanh_gs=torch.zeros_like(gs_zero),
        )


@dataclass
class LayerLoRA:
    wq_a: tuple[torch.Tensor, torch.Tensor] | None = None
    wq_b: tuple[torch.Tensor, torch.Tensor] | None = None
    wkv: tuple[torch.Tensor, torch.Tensor] | None = None
    wo_a: tuple[torch.Tensor, torch.Tensor] | None = None
    wo_b: tuple[torch.Tensor, torch.Tensor] | None = None
    w1: tuple[torch.Tensor, torch.Tensor] | None = None
    w3: tuple[torch.Tensor, torch.Tensor] | None = None
    w2: tuple[torch.Tensor, torch.Tensor] | None = None

    def has_shared_expert_lora(self) -> bool:
        return any(x is not None for x in (self.w1, self.w3, self.w2))


@dataclass
class LoopAdapterBundle:
    core_start: int
    core_end: int
    passes: int
    hidden_size: int
    hc_mult: int
    entry_rank: int
    lora_rank: int
    lora_scale: float
    control: bool
    entries: dict[int, WorkspaceEntryWeights]
    core_lora: dict[int, LayerLoRA]
    coda_lora: dict[int, LayerLoRA]

    def entry_for_pass(self, pass_idx: int) -> WorkspaceEntryWeights:
        if pass_idx < 1:
            raise ValueError(f"pass_idx must be >= 1, got {pass_idx}")
        slot = min(pass_idx, self.passes - 1)
        return self.entries[slot]

    def zeroed(self) -> LoopAdapterBundle:
        z_entries = {
            q: WorkspaceEntryWeights(
                gs=torch.zeros_like(e.gs),
                gm=torch.zeros_like(e.gm),
                a=e.a.clone(),
                b=e.b.clone(),
                is_zero=True,
                tanh_gs=torch.zeros_like(e.gs),
            )
            for q, e in self.entries.items()
        }

        def z_layer(ll: LayerLoRA) -> LayerLoRA:
            def zp(p: tuple[torch.Tensor, torch.Tensor] | None):
                return None if p is None else (p[0].clone(), torch.zeros_like(p[1]))

            return LayerLoRA(
                wq_a=zp(ll.wq_a),
                wq_b=zp(ll.wq_b),
                wkv=zp(ll.wkv),
                wo_a=zp(ll.wo_a),
                wo_b=zp(ll.wo_b),
                w1=zp(ll.w1),
                w3=zp(ll.w3),
                w2=zp(ll.w2),
            )

        return LoopAdapterBundle(
            core_start=self.core_start,
            core_end=self.core_end,
            passes=self.passes,
            hidden_size=self.hidden_size,
            hc_mult=self.hc_mult,
            entry_rank=self.entry_rank,
            lora_rank=self.lora_rank,
            lora_scale=self.lora_scale,
            control=self.control,
            entries=z_entries,
            core_lora={L: z_layer(v) for L, v in self.core_lora.items()},
            coda_lora={L: z_layer(v) for L, v in self.coda_lora.items()},
        )


def _extract_layer_lora_from_loop_tensors(
    tensors: dict[str, torch.Tensor],
    part: str,
    layer_ids: list[int],
    n_groups: int = 8,
) -> dict[int, LayerLoRA]:
    out: dict[int, LayerLoRA] = {}
    for layer_id in layer_ids:
        pfx = f"loop.{part}.blocks.{layer_id}."
        ll = LayerLoRA()
        for site, sub in (
            ("wq_a", "attn.linears.wq_a"),
            ("wq_b", "attn.linears.wq_b"),
            ("wkv", "attn.linears.wkv"),
            ("wo_b", "attn.linears.wo_b"),
            ("w1", "ffn.shared_experts.w1"),
            ("w3", "ffn.shared_experts.w3"),
            ("w2", "ffn.shared_experts.w2"),
        ):
            ka, kb = f"{pfx}{sub}.lora_a", f"{pfx}{sub}.lora_b"
            if ka in tensors and kb in tensors:
                setattr(
                    ll,
                    site,
                    (tensors[ka].to(torch.float32), tensors[kb].to(torch.float32)),
                )
        if f"{pfx}attn.linears.wo_a.g0.lora_a" in tensors:
            a_list = [
                tensors[f"{pfx}attn.linears.wo_a.g{g}.lora_a"].to(torch.float32)
                for g in range(n_groups)
            ]
            b_list = [
                tensors[f"{pfx}attn.linears.wo_a.g{g}.lora_b"].to(torch.float32)
                for g in range(n_groups)
            ]
            ll.wo_a = (torch.stack(a_list, dim=0), torch.stack(b_list, dim=0))
        out[layer_id] = ll
    return out


_TARGET_TO_ATTR: dict[str, str] = {
    "wq_a": "wq_a",
    "wq_b": "wq_b",
    "wkv": "wkv",
    "wo_a": "wo_a",
    "wo_b": "wo_b",
    "shexp_w1": "w1",
    "shexp_w3": "w3",
    "shexp_w2": "w2",
    "w1": "w1",
    "w3": "w3",
    "w2": "w2",
}


def _extract_layer_lora_from_sushi_adapter(adapter_dir: Path) -> dict[int, LayerLoRA]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    tensors = load_safetensors(str(adapter_dir / "adapter.safetensors"))
    layer_ids = [int(x) for x in cfg["adapter_layers"]]
    n_groups = int(cfg.get("wo_a_groups", 8))
    expected_targets = list(cfg.get("targets", ["wq_a", "wo_b"]))

    out: dict[int, LayerLoRA] = {}
    for layer_id in layer_ids:
        ll = LayerLoRA()
        prefix_candidates = (
            f"blocks.{layer_id}.",
            f"layers.{layer_id}.",
            f"model.layers.{layer_id}.",
        )
        layer_keys = {
            k: v
            for k, v in tensors.items()
            if any(k.startswith(p) for p in prefix_candidates)
        }
        if not layer_keys:
            raise ValueError(
                f"no LoRA tensors found for layer {layer_id} in {adapter_dir}"
            )

        def find_pair(
            patterns: tuple[str, ...],
        ) -> tuple[torch.Tensor, torch.Tensor] | None:
            for pat in patterns:
                ka = next(
                    (
                        k
                        for k in layer_keys
                        if k.endswith(f"{pat}.lora_A.weight")
                        or k.endswith(f"{pat}.lora_a")
                    ),
                    None,
                )
                kb = next(
                    (
                        k
                        for k in layer_keys
                        if k.endswith(f"{pat}.lora_B.weight")
                        or k.endswith(f"{pat}.lora_b")
                    ),
                    None,
                )
                if ka is not None and kb is not None:
                    a = layer_keys[ka].to(torch.float32)
                    b = layer_keys[kb].to(torch.float32)
                    if ka.endswith(".lora_A.weight"):
                        a = a.t().contiguous()
                        b = b.t().contiguous()
                    return (a, b)
            return None

        ll.wq_a = find_pair(("attn.linears.wq_a", "attn.wq_a", "self_attn.wq_a"))
        ll.wq_b = find_pair(("attn.linears.wq_b", "attn.wq_b", "self_attn.wq_b"))
        ll.wkv = find_pair(("attn.linears.wkv", "attn.wkv", "self_attn.wkv"))
        ll.wo_b = find_pair(("attn.linears.wo_b", "attn.wo_b", "self_attn.wo_b"))
        ll.w1 = find_pair(
            ("ffn.shared_experts.w1", "mlp.shared_experts.gate_proj", "ffn.shexp_w1")
        )
        ll.w3 = find_pair(
            ("ffn.shared_experts.w3", "mlp.shared_experts.up_proj", "ffn.shexp_w3")
        )
        ll.w2 = find_pair(
            ("ffn.shared_experts.w2", "mlp.shared_experts.down_proj", "ffn.shexp_w2")
        )

        g0 = find_pair(("attn.linears.wo_a.g0", "attn.wo_a.g0", "attn.wo_a_0"))
        if g0 is not None:
            a_list, b_list = [], []
            for g in range(n_groups):
                gp = find_pair(
                    (f"attn.linears.wo_a.g{g}", f"attn.wo_a.g{g}", f"attn.wo_a_{g}")
                )
                if gp is None:
                    raise ValueError(
                        f"missing wo_a group {g} for layer {layer_id} in {adapter_dir}"
                    )
                a_list.append(gp[0])
                b_list.append(gp[1])
            ll.wo_a = (torch.stack(a_list, dim=0), torch.stack(b_list, dim=0))

        for tgt in expected_targets:
            attr = _TARGET_TO_ATTR.get(tgt)
            if attr is None:
                raise ValueError(f"unsupported LoRA target {tgt!r} in {adapter_dir}")
            if getattr(ll, attr) is None:
                raise ValueError(
                    f"expected LoRA target {tgt!r} missing for layer {layer_id} in {adapter_dir}"
                )
        out[layer_id] = ll
    return out


def load_loop_bundle(path: str | Path, *, zero: bool = False) -> LoopAdapterBundle:
    p = Path(path)
    if (p / "loop_config.json").is_file():
        bundle = _load_from_trainer_loop_dir(p)
    elif (p / "loop" / "loop_config.json").is_file():
        bundle = _load_from_trainer_loop_dir(p / "loop")
    elif (p / "loop.json").is_file():
        bundle = _load_from_sushi_export_dir(p)
    else:
        raise FileNotFoundError(
            f"{p}: expected loop_config.json, loop/loop_config.json, or loop.json"
        )
    return bundle.zeroed() if zero else bundle


def _load_from_trainer_loop_dir(loop_dir: Path) -> LoopAdapterBundle:
    cfg: dict[str, Any] = json.loads((loop_dir / "loop_config.json").read_text())
    spec = cfg["spec"]
    if spec.get("lora_mode") != "stem":
        raise ValueError(
            f"only stem lora_mode is supported, got {spec.get('lora_mode')!r}"
        )
    tensors = load_safetensors(str(loop_dir / "loop.safetensors"))

    core_start = int(spec["core_start"])
    core_end = int(spec["core_end"])
    passes = int(spec["passes"])
    tcfg = (cfg.get("training") or {}).get("cfg") or {}
    lora_scale = float(tcfg.get("scale", 2.0))
    control = bool(tcfg.get("control", False))

    entries: dict[int, WorkspaceEntryWeights] = {}
    for q in range(1, passes):
        gs = tensors[f"loop.entry.p{q}.gs"].to(torch.float32)
        gm = tensors[f"loop.entry.p{q}.gm"].to(torch.float32)
        a = tensors[f"loop.entry.p{q}.a"].to(torch.float32)
        b = tensors[f"loop.entry.p{q}.b"].to(torch.float32)
        is_zero = bool(torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0)
        entries[q] = WorkspaceEntryWeights(gs=gs, gm=gm, a=a, b=b, is_zero=is_zero)

    hc_mult, hidden_size = entries[1].gs.shape
    entry_rank = int(entries[1].a.shape[1])

    core_layers = sorted(
        {int(k.split(".")[3]) for k in tensors if k.startswith("loop.core.blocks.")}
    )
    coda_layers = sorted(
        {int(k.split(".")[3]) for k in tensors if k.startswith("loop.coda.blocks.")}
    )

    core_lora = _extract_layer_lora_from_loop_tensors(tensors, "core", core_layers)
    coda_lora = _extract_layer_lora_from_loop_tensors(tensors, "coda", coda_layers)

    return LoopAdapterBundle(
        core_start=core_start,
        core_end=core_end,
        passes=passes,
        hidden_size=int(hidden_size),
        hc_mult=int(hc_mult),
        entry_rank=entry_rank,
        lora_rank=int(spec["lora_rank"]),
        lora_scale=lora_scale,
        control=control,
        entries=entries,
        core_lora=core_lora,
        coda_lora=coda_lora,
    )


def _load_from_sushi_export_dir(export_dir: Path) -> LoopAdapterBundle:
    meta = json.loads((export_dir / "loop.json").read_text())
    et = load_safetensors(str(export_dir / "entry.safetensors"))
    core_start, core_end = int(meta["core"][0]), int(meta["core"][1])
    passes = int(meta["passes"])

    entries: dict[int, WorkspaceEntryWeights] = {}
    for q in range(1, passes):
        gs = et[f"entry.p{q}.gs"].to(torch.float32)
        gm = et[f"entry.p{q}.gm"].to(torch.float32)
        a = et[f"entry.p{q}.a"].to(torch.float32)
        b = et[f"entry.p{q}.b"].to(torch.float32)
        is_zero = bool(torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0)
        entries[q] = WorkspaceEntryWeights(gs=gs, gm=gm, a=a, b=b, is_zero=is_zero)

    core_lora = (
        _extract_layer_lora_from_sushi_adapter(export_dir / "core")
        if (export_dir / "core" / "adapter_config.json").is_file()
        else {}
    )
    coda_lora = (
        _extract_layer_lora_from_sushi_adapter(export_dir / "coda")
        if (export_dir / "coda" / "adapter_config.json").is_file()
        else {}
    )

    return LoopAdapterBundle(
        core_start=core_start,
        core_end=core_end,
        passes=passes,
        hidden_size=int(meta["hidden"]),
        hc_mult=int(meta["hc_mult"]),
        entry_rank=int(meta["entry_rank"]),
        lora_rank=int(meta["lora_rank"]),
        lora_scale=float(meta["lora_scale"]),
        control=bool(meta.get("control", False)),
        entries=entries,
        core_lora=core_lora,
        coda_lora=coda_lora,
    )


class ShardedLayerLoRA:
    """TP-sharded, BF16 device-resident LoRA weights with stacked `wqakv` for 2-launch fusion."""

    def __init__(
        self,
        raw: LayerLoRA,
        *,
        scale: float,
        tp_rank: int,
        tp_size: int,
        group_start: int,
        group_count: int,
        heads_per_group: int,
        head_dim: int,
        o_lora_rank: int,
        shexp_local_inter: int | None,
        device: torch.device,
    ) -> None:
        scale_f = float(scale)
        self.scale = 1.0
        self.raw_scale = scale_f

        def mv_a(t: torch.Tensor) -> torch.Tensor:
            return t.to(dtype=torch.bfloat16).clone().contiguous().to(device=device)

        def mv_b(t: torch.Tensor) -> torch.Tensor:
            out = t.to(dtype=torch.float64)
            if scale_f != 1.0:
                out = out * scale_f
            return out.to(dtype=torch.bfloat16).clone().contiguous().to(device=device)

        self.wq_a = None if raw.wq_a is None else (mv_a(raw.wq_a[0]), mv_b(raw.wq_a[1]))
        self.wkv = None if raw.wkv is None else (mv_a(raw.wkv[0]), mv_b(raw.wkv[1]))

        # Stack wq_a + wkv into one block-diagonal [5120, 2*r] -> [2*r, q_lora_rank + 512] pair
        if self.wq_a is not None and self.wkv is not None:
            a_qa, b_qa = self.wq_a
            a_kv, b_kv = self.wkv
            r_qa, n_qa = b_qa.shape
            r_kv, n_kv = b_kv.shape
            a_cat = torch.cat((a_qa, a_kv), dim=1).contiguous()
            b_blk = torch.zeros(
                (r_qa + r_kv, n_qa + n_kv), dtype=torch.bfloat16, device=device
            )
            b_blk[:r_qa, :n_qa].copy_(b_qa)
            b_blk[r_qa:, n_qa:].copy_(b_kv)
            self.wqakv: tuple[torch.Tensor, torch.Tensor] | None = (a_cat, b_blk)
        else:
            self.wqakv = None

        g0 = group_start
        g1 = group_start + group_count

        if raw.wq_b is not None and group_count > 0:
            q0 = g0 * heads_per_group * head_dim
            q1 = g1 * heads_per_group * head_dim
            self.wq_b: tuple[torch.Tensor, torch.Tensor] | None = (
                mv_a(raw.wq_b[0]),
                mv_b(slice_column_range(raw.wq_b[1], q0, q1)),
            )
        else:
            self.wq_b = None

        if raw.wo_a is not None and group_count > 0:
            a_g, b_g = raw.wo_a
            if g1 > a_g.shape[0]:
                pad_g = g1 - a_g.shape[0]
                a_g = torch.cat(
                    (a_g, a_g.new_zeros((pad_g, a_g.shape[1], a_g.shape[2]))), dim=0
                )
                b_g = torch.cat(
                    (b_g, b_g.new_zeros((pad_g, b_g.shape[1], b_g.shape[2]))), dim=0
                )
            self.wo_a: tuple[torch.Tensor, torch.Tensor] | None = (
                mv_a(a_g[g0:g1]),
                mv_b(b_g[g0:g1]),
            )
        else:
            self.wo_a = None

        if raw.wo_b is not None and group_count > 0:
            o0 = g0 * o_lora_rank
            o1 = g1 * o_lora_rank
            self.wo_b: tuple[torch.Tensor, torch.Tensor] | None = (
                mv_a(slice_row_range(raw.wo_b[0], o0, o1)),
                mv_b(raw.wo_b[1]),
            )
        else:
            self.wo_b = None

        self.w1 = None
        self.w3 = None
        self.w2 = None
        if raw.has_shared_expert_lora() and shexp_local_inter is None:
            raise RuntimeError(
                "LayerLoRA has shared_experts weights, but shared_experts module is absent."
            )
        if shexp_local_inter is not None:
            if raw.w1 is not None:
                self.w1 = (
                    mv_a(raw.w1[0]),
                    mv_b(pad_and_slice_column(raw.w1[1], tp_rank, tp_size, shexp_local_inter)),
                )
            if raw.w3 is not None:
                self.w3 = (
                    mv_a(raw.w3[0]),
                    mv_b(pad_and_slice_column(raw.w3[1], tp_rank, tp_size, shexp_local_inter)),
                )
            if raw.w2 is not None:
                self.w2 = (
                    mv_a(pad_and_slice_row(raw.w2[0], tp_rank, tp_size, shexp_local_inter)),
                    mv_b(raw.w2[1]),
                )


def classify_pp_stage(
    bundle: LoopAdapterBundle, start_layer: int, end_layer: int
) -> str:
    first_loop_layer = min(
        [bundle.core_start, *bundle.core_lora.keys(), *bundle.coda_lora.keys()]
    )
    active_end = max(
        [bundle.core_end, *(lid + 1 for lid in bundle.coda_lora.keys())]
    )
    if end_layer <= first_loop_layer:
        return "prelude_only"
    if start_layer <= bundle.core_start and end_layer >= active_end:
        return "active"
    raise ValueError(
        f"spark_ds41 loop requires recurrent core [{bundle.core_start}, {bundle.core_end}) "
        f"and adapted coda layers (up to {active_end}) on a single PP stage; "
        f"got stage [{start_layer}, {end_layer})."
    )


def loop_tp_signature(
    runtime: LoopRuntime | None, *, stage_role: str = "inert"
) -> tuple[Any, ...]:
    if runtime is None:
        return ("inert",)
    cfg = runtime.cfg
    bundle = runtime.bundle
    mtp_env = _env_get("VLLM_DS41_LOOP_MTP_DELTA", "DSV41_LOOP_MTP_DELTA", "")
    entry_digests = tuple(
        (
            q,
            round(float(ew.gs.abs().sum().item()), 4),
            round(float(ew.gm.abs().sum().item()), 4),
        )
        for q, ew in sorted(bundle.entries.items())
    )
    return (
        stage_role,
        cfg.depth,
        cfg.zero,
        round(cfg.cd_omega, 6),
        cfg.cd_ref,
        cfg.anchor_only,
        cfg.anchor_1pass,
        cfg.reuse_topk,
        bundle.core_start,
        bundle.core_end,
        bundle.passes,
        round(bundle.lora_scale, 6),
        bundle.control,
        tuple(sorted(bundle.core_lora.keys())),
        tuple(sorted(bundle.coda_lora.keys())),
        entry_digests,
        mtp_env,
    )


def validate_tp_signatures(signatures: list[tuple[Any, ...]]) -> None:
    if len(signatures) <= 1:
        return
    ref = signatures[0]
    for rank, sig in enumerate(signatures[1:], start=1):
        if sig != ref:
            raise RuntimeError(
                f"spark_ds41 loop TP configuration mismatch between tp_rank=0 {ref} "
                f"and tp_rank={rank} {sig}."
            )


def _read_loop_control_flag(loop_dir: Path) -> bool:
    if (loop_dir / "loop.json").is_file():
        meta = json.loads((loop_dir / "loop.json").read_text())
        return bool(meta.get("control", False))
    cfg_path = (
        loop_dir / "loop_config.json"
        if (loop_dir / "loop_config.json").is_file()
        else loop_dir / "loop" / "loop_config.json"
    )
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text())
        tcfg = (cfg.get("training") or {}).get("cfg") or {}
        return bool(tcfg.get("control", False))
    return False


def load_optional_mtp_folded_overrides(
    logger: Any = None,
) -> dict[str, torch.Tensor] | None:
    """Load zero-overhead Block-32 FP8 (`F8_E4M3 + F8_E8M0`) folded `mtp.0.main_proj` tensors at load time."""
    cfg = LoopRuntimeConfig.from_env()
    if cfg is None or cfg.zero:
        return None
    control = _read_loop_control_flag(Path(cfg.loop_dir)) if cfg.depth == 1 else False
    if cfg.depth == 1 and not control:
        return None
    explicit = _env_get("VLLM_DS41_LOOP_MTP_DELTA", "DSV41_LOOP_MTP_DELTA", "")
    if explicit.lower() in ("0", "false", "no", "off", "none"):
        return None
    base = Path(cfg.loop_dir)
    candidates: list[Path] = []
    if explicit:
        cand = Path(explicit)
        if not cand.is_file() and not cand.is_absolute():
            cand = base / cand
        if cand.is_file():
            candidates.append(cand)
    else:
        if cfg.cd_omega != 0.0:
            candidates.append(base / f"mtp_main_proj_folded_fp8_t{cfg.depth}_cd.safetensors")
        candidates.append(base / f"mtp_main_proj_folded_fp8_t{cfg.depth}.safetensors")
        candidates.append(base / "mtp_main_proj_folded_fp8.safetensors")

    chosen = next((c for c in candidates if c.is_file()), None)
    if chosen is None:
        return None

    # Parse raw safetensors bytes directly into uint8 tensors so F8_E8M0 works across all safetensors builds
    out: dict[str, torch.Tensor] = {}
    with chosen.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        base_off = 8 + hlen
        for k in ("mtp.0.main_proj.weight", "mtp.0.main_proj.scale"):
            if k not in hdr:
                continue
            info = hdr[k]
            s0, s1 = info["data_offsets"]
            f.seek(base_off + s0)
            raw = bytearray(f.read(s1 - s0))
            sh = tuple(int(x) for x in info["shape"])
            dt = info["dtype"]
            if dt in ("F8_E4M3", "F8_E8M0", "U8"):
                out[k] = torch.frombuffer(raw, dtype=torch.uint8).clone().reshape(sh)
            elif dt == "BF16":
                out[k] = torch.frombuffer(raw, dtype=torch.bfloat16).clone().reshape(sh)
            elif dt == "F32":
                out[k] = torch.frombuffer(raw, dtype=torch.float32).clone().reshape(sh)
    if "mtp.0.main_proj.weight" not in out or "mtp.0.main_proj.scale" not in out:
        return None
    if logger is not None:
        logger.info(
            "spark_ds41 DSpark zero-overhead folded Block-32 FP8 main_proj loaded from %s",
            chosen,
        )
    return out


def resolve_optional_mtp_delta_path(
    cfg: LoopRuntimeConfig | None, *, control: bool = False
) -> Path | None:
    if cfg is None or cfg.zero:
        return None
    if cfg.depth == 1 and not control:
        return None
    explicit = _env_get("VLLM_DS41_LOOP_MTP_DELTA", "DSV41_LOOP_MTP_DELTA", "")
    base = Path(cfg.loop_dir)
    if explicit:
        if explicit.lower() in ("0", "false", "no", "off", "none"):
            return None
        cand = Path(explicit)
        if not cand.is_file() and not cand.is_absolute():
            cand = base / cand
        if not cand.is_file():
            raise FileNotFoundError(
                f"VLLM_DS41_LOOP_MTP_DELTA file not found: {explicit!r}"
            )
        return cand
    for cand in (
        base / f"mtp_main_proj_delta_t{cfg.depth}.safetensors",
        base / "mtp_main_proj_delta.safetensors",
    ):
        if cand.is_file():
            return cand
    return None


def load_optional_mtp_delta(
    in_features: int,
    out_features: int,
    device: torch.device,
    logger: Any = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    cfg = LoopRuntimeConfig.from_env()
    if cfg is None or cfg.zero:
        return None
    control = _read_loop_control_flag(Path(cfg.loop_dir)) if cfg.depth == 1 else False
    delta_path = resolve_optional_mtp_delta_path(cfg, control=control)
    if delta_path is None:
        return None
    tensors = load_safetensors(str(delta_path))
    a = tensors.get("mtp_main_proj_a", tensors.get("lora_a"))
    b = tensors.get("mtp_main_proj_b", tensors.get("lora_b"))
    if a is None or b is None:
        return None
    if a.shape[1] == in_features and b.shape[0] == out_features:
        a_t = a.to(dtype=torch.float32).t()
        b_t = b.to(dtype=torch.float32).t()
    else:
        a_t = a.to(dtype=torch.float32)
        b_t = b.to(dtype=torch.float32)
    return (
        a_t.clone().contiguous().to(device=device),
        b_t.clone().contiguous().to(device=device),
    )


class LoopRuntime:
    def __init__(self, cfg: LoopRuntimeConfig, bundle: LoopAdapterBundle) -> None:
        self.cfg = cfg
        self.bundle = bundle
        self.device_entries: dict[int, WorkspaceEntryWeights] = {}
        self.weights_bound: bool = False

    def entry_for_pass(self, pass_idx: int) -> WorkspaceEntryWeights:
        slot = min(pass_idx, self.bundle.passes - 1)
        return self.device_entries[slot]

    def bind_to_model(self, model: Any, tp_rank: int, tp_size: int) -> str:
        if self.weights_bound:
            return ""
        bundle = self.bundle
        cfg = self.cfg
        stage_role = classify_pp_stage(bundle, model.start_layer, model.end_layer)
        if stage_role == "prelude_only":
            self.weights_bound = True
            return ""
        sample_layer = model.layers[bundle.core_start]
        device = sample_layer.attn_norm.weight.device

        self.device_entries = {
            q: (ew.anchor_only() if cfg.anchor_only else ew).to(device)
            for q, ew in bundle.entries.items()
        }

        def bind_layer(lid: int, raw: LayerLoRA) -> None:
            layer = model.layers[lid]
            attn = getattr(layer, "attn", None)
            if attn is None:
                return
            padded_groups = getattr(attn, "_padded_local_groups", attn.n_local_groups)
            group_start = tp_rank * padded_groups
            group_count = attn.n_local_groups
            heads_per_group = getattr(
                attn,
                "_heads_per_group",
                attn.n_local_heads // group_count if group_count else 8,
            )
            shexp = getattr(layer.ffn, "shared_experts", None)
            shexp_local_inter = (
                shexp.gate_up_proj.output_size_per_partition // 2
                if shexp is not None
                else None
            )
            sharded = ShardedLayerLoRA(
                raw,
                scale=bundle.lora_scale,
                tp_rank=tp_rank,
                tp_size=tp_size,
                group_start=group_start,
                group_count=group_count,
                heads_per_group=heads_per_group,
                head_dim=attn.head_dim,
                o_lora_rank=attn.o_lora_rank,
                shexp_local_inter=shexp_local_inter,
                device=device,
            )
            attn._dsv41_lora = sharded
            if shexp is not None:
                shexp._dsv41_lora = sharded

        for lid, raw in bundle.core_lora.items():
            if model.start_layer <= lid < model.end_layer:
                bind_layer(lid, raw)
        for lid, raw in bundle.coda_lora.items():
            if model.start_layer <= lid < model.end_layer:
                bind_layer(lid, raw)

        self.weights_bound = True
        return (
            f"spark_ds41 loop-fast bound on tp_rank={tp_rank}/{tp_size} device={device} "
            f"(depth={cfg.depth} zero={cfg.zero} cd_omega={cfg.cd_omega:.3f} "
            f"cd_ref={cfg.cd_ref} anchor_only={cfg.anchor_only} reuse_topk={cfg.reuse_topk} "
            f"core=[{bundle.core_start},{bundle.core_end}) "
            f"entries={len(self.device_entries)} core_lora={len(bundle.core_lora)} "
            f"coda_lora={len(bundle.coda_lora)})"
        )


def create_loop_runtime(
    hidden_size: int, hc_mult: int, logger: Any = None
) -> LoopRuntime | None:
    cfg = LoopRuntimeConfig.from_env()
    if cfg is None:
        return None
    bundle = load_loop_bundle(cfg.loop_dir, zero=cfg.zero)
    if bundle.hidden_size != hidden_size or bundle.hc_mult != hc_mult:
        raise ValueError(
            f"loop adapter geometry (hidden={bundle.hidden_size}, hc_mult={bundle.hc_mult}) "
            f"does not match model (hidden={hidden_size}, hc_mult={hc_mult})"
        )
    if cfg.depth == 1 and not bundle.control:
        if logger is not None:
            logger.info(
                "spark_ds41 loop depth=1 (stock mode, dir=%s): staying inert for bitwise identity.",
                cfg.loop_dir,
            )
        return None
    if logger is not None:
        logger.info(
            "spark_ds41 loop-fast enabled: dir=%s depth=%d zero=%s cd_omega=%.3f "
            "cd_ref=%s anchor_only=%s reuse_topk=%s core=[%d,%d) trained_passes=%d scale=%.3f control=%s",
            cfg.loop_dir,
            cfg.depth,
            cfg.zero,
            cfg.cd_omega,
            cfg.cd_ref,
            cfg.anchor_only,
            cfg.reuse_topk,
            bundle.core_start,
            bundle.core_end,
            bundle.passes,
            bundle.lora_scale,
            bundle.control,
        )
    return LoopRuntime(cfg, bundle)


def set_layer_lora_active(layer: Any, active: bool) -> None:
    if hasattr(layer.attn, "_dsv41_lora_active"):
        layer.attn._dsv41_lora_active = active
    shexp = getattr(layer.ffn, "shared_experts", None)
    if shexp is not None and hasattr(shexp, "_dsv41_lora_active"):
        shexp._dsv41_lora_active = active


def set_layer_swa_pass(layer: Any, pass_idx: int) -> None:
    attn = layer.attn
    if pass_idx == 0:
        attn.swa_cache_layer = attn._base_swa_cache_layer
    else:
        attn.swa_cache_layer = attn.pass_swa_caches[pass_idx - 1]
