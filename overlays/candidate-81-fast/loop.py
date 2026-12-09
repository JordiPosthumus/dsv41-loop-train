# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-TileLang recurrent-depth loop adapter & LoopCD-Hidden runtime for spark_ds41 (candidate-81+).

Key capabilities:
  1. 100% pure @tilelang.jit runtime kernels pre-declared via prepare (zero legacy JIT dependencies).
  2. Strict 0/182 batch-invariant LoRA & WorkspaceEntry execution (fixed block_M=16, no Split-K).
  3. Stacked wq_a + wkv (`wqakv`) + in-place MXFP8 / BF16 TileLang LoRA addition.
  4. Zero-overhead load-time Block-32 FP8 (`F8_E4M3 + UE8M0`) DSpark `mtp.0.main_proj` override loader.
  5. Opt-in `VLLM_DS41_LOOP_ANCHOR_1PASS=1` 1-pass Anchor-Only execution (40 vs 52 layer-blocks/token).
  6. Uneven-TP water-filling shard placement (`_attn_shard_rank` / `_moe_shard_rank`) & `trim_padded_moe` support.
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
    return torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + ENTRY_EPS)


def _sanitize_f32_bf16_finite(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(
        x.to(torch.float32),
        nan=0.0,
        posinf=BF16_FINITE_MAX,
        neginf=-BF16_FINITE_MAX,
    ).clamp(-BF16_FINITE_MAX, BF16_FINITE_MAX)


def _safe_norm_and_rms(x_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = x_f32.abs().amax(dim=-1, keepdim=True)
    use_scale = amax > FP32_SAFE_RMS_THRESHOLD
    scale = torch.where(use_scale, amax, torch.ones_like(amax))
    xs = torch.where(use_scale, x_f32 / scale, x_f32)
    eps = torch.where(
        use_scale, torch.zeros_like(scale), torch.full_like(scale, ENTRY_EPS)
    )
    rms_xs = torch.sqrt(torch.mean(xs * xs, dim=-1, keepdim=True) + eps)
    rms_xs_safe = torch.where(rms_xs > 0.0, rms_xs, torch.ones_like(rms_xs))
    nx = xs / rms_xs_safe
    rms_x = torch.where(use_scale, scale * rms_xs_safe, rms_xs)
    return nx, rms_x


def _entry_apply_chunk_cpu(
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


def _entry_apply_chunk(
    anchor: torch.Tensor,
    s: torch.Tensor,
    tanh_gs: torch.Tensor,
    gm: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor:
    if anchor.is_cuda:
        from spark_ds41.tilelang import loop as tl_loop

        return tl_loop.entry_apply_chunk_cuda(
            anchor, s, tanh_gs, gm, a, b, ENTRY_EPS
        )
    return _entry_apply_chunk_cpu(anchor, s, tanh_gs, gm, a, b)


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
    if omega == 0.0:
        return final
    if final.shape != ref.shape:
        raise ValueError(f"final shape {final.shape} != ref shape {ref.shape}")

    if final.is_cuda:
        from spark_ds41.tilelang import loop as tl_loop

        t = final.shape[0]
        if t <= ENTRY_CHUNK_TOKENS:
            return tl_loop.loop_cd_cuda(final, ref, float(omega), ENTRY_EPS)
        out = torch.empty_like(final)
        for start in range(0, t, ENTRY_CHUNK_TOKENS):
            end = min(start + ENTRY_CHUNK_TOKENS, t)
            out[start:end] = tl_loop.loop_cd_cuda(
                final[start:end], ref[start:end], float(omega), ENTRY_EPS
            )
        return out

    def _cd_chunk_cpu(f_c: torch.Tensor, r_c: torch.Tensor) -> torch.Tensor:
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
        return _cd_chunk_cpu(final, ref)
    out = torch.empty_like(final)
    for start in range(0, t, ENTRY_CHUNK_TOKENS):
        end = min(start + ENTRY_CHUNK_TOKENS, t)
        out[start:end] = _cd_chunk_cpu(final[start:end], ref[start:end])
    return out


# ============================================================================
# Pure-TileLang Batch-Invariant LoRA Dispatchers (Zero Triton, Zero Temp [M, N])
# ============================================================================


def lora_bf16_add_inplace(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    a_t: torch.Tensor | None = None,
    b_t: torch.Tensor | None = None,
) -> None:
    """In-place ``out += (x @ a) @ b`` using fixed-block_M=16 TileLang on CUDA."""
    x_2d = x.reshape(-1, x.shape[-1])
    rows = int(x_2d.shape[0])
    if rows == 0:
        return
    out_2d = out.view(rows, -1)
    a_bf16 = a if a.dtype == torch.bfloat16 else a.to(torch.bfloat16)
    b_bf16 = b if b.dtype == torch.bfloat16 else b.to(torch.bfloat16)
    x_bf16 = x_2d if x_2d.dtype == torch.bfloat16 else x_2d.to(torch.bfloat16)
    k, r = int(a_bf16.shape[0]), int(a_bf16.shape[1])
    n = int(b_bf16.shape[1])

    if out_2d.is_cuda:
        from spark_ds41.tilelang import loop as tl_loop

        if tl_loop.can_use_tilelang_bf16_lora(k, r, n, out_2d):
            at = a_t if a_t is not None else a_bf16.t().contiguous()
            bt = b_t if b_t is not None else b_bf16.t().contiguous()
            tl_loop.lora_bf16_add_inplace_cuda(x_bf16, at, bt, out_2d)
            return

    mid = torch.matmul(x_bf16, a_bf16)
    if out_2d.dtype == torch.bfloat16 and out_2d.is_contiguous():
        out_2d.addmm_(mid, b_bf16)
    else:
        out_2d.add_(
            torch.matmul(mid.to(torch.float32), b_bf16.to(torch.float32)).to(
                out_2d.dtype
            )
        )


def lora_mxfp8_add_inplace(
    values: torch.Tensor,
    scales: torch.Tensor,
    rows: int,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    *,
    a_t: torch.Tensor | None = None,
    b_t: torch.Tensor | None = None,
) -> None:
    """In-place ``out[:rows] += (dequant_mxfp8(values, scales) @ a) @ b`` via TileLang."""
    if rows <= 0:
        return
    out_2d = out.view(rows, -1)
    a_bf16 = a if a.dtype == torch.bfloat16 else a.to(torch.bfloat16)
    b_bf16 = b if b.dtype == torch.bfloat16 else b.to(torch.bfloat16)
    k, r = int(a_bf16.shape[0]), int(a_bf16.shape[1])
    n = int(b_bf16.shape[1])

    if values.is_cuda:
        from spark_ds41.tilelang import loop as tl_loop

        if tl_loop.can_use_tilelang_bf16_lora(k, r, n, out_2d):
            at = a_t if a_t is not None else a_bf16.t().contiguous()
            bt = b_t if b_t is not None else b_bf16.t().contiguous()
            tl_loop.lora_mxfp8_add_inplace_cuda(
                values, scales, rows, at, bt, out_2d
            )
            return

    x_f32 = dequant_mxfp8_f32(values, scales, rows)
    lora_bf16_add_inplace(
        x_f32.to(torch.bfloat16), a_bf16, b_bf16, out_2d, a_t=a_t, b_t=b_t
    )


def apply_wqa_wkv_lora_inplace(
    hidden_states: torch.Tensor,
    qr_kv: torch.Tensor,
    q_lora_rank: int,
    lora: Any,
) -> None:
    wqakv = getattr(lora, "wqakv", None)
    if wqakv is not None:
        wqakv_t = getattr(lora, "wqakv_t", (None, None))
        lora_bf16_add_inplace(
            hidden_states,
            wqakv[0],
            wqakv[1],
            qr_kv,
            a_t=wqakv_t[0],
            b_t=wqakv_t[1],
        )
        return
    if lora.wq_a is not None:
        lora_bf16_add_inplace(
            hidden_states, lora.wq_a[0], lora.wq_a[1], qr_kv[..., :q_lora_rank]
        )
    if lora.wkv is not None:
        lora_bf16_add_inplace(
            hidden_states, lora.wkv[0], lora.wkv[1], qr_kv[..., q_lora_rank:]
        )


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
    if values.is_cuda:
        from spark_ds41.tilelang import loop as tl_loop

        return tl_loop.dequant_mxfp8_f32_cuda(values, scales, rows)
    n_blocks = k // 32
    v = values[:rows].to(torch.float32).view(rows, n_blocks, 32)
    v = torch.where(torch.isfinite(v), v, torch.zeros_like(v))
    s_i32 = scales.view(torch.uint8)[:rows, :n_blocks].to(torch.int32).clamp(max=254)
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
    """TP-sharded, BF16 device-resident LoRA weights with pre-transposed TileLang views."""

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
        moe_shard_rank: int | None = None,
        shexp_padded_stride: int | None = None,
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

        def make_t_pair(
            pair: tuple[torch.Tensor, torch.Tensor] | None,
        ) -> tuple[torch.Tensor, torch.Tensor] | None:
            if pair is None or pair[0].numel() == 0 or pair[1].numel() == 0:
                return None
            return (pair[0].t().contiguous(), pair[1].t().contiguous())

        self.wq_a = None if raw.wq_a is None else (mv_a(raw.wq_a[0]), mv_b(raw.wq_a[1]))
        self.wkv = None if raw.wkv is None else (mv_a(raw.wkv[0]), mv_b(raw.wkv[1]))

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
        self.wqakv_t = make_t_pair(self.wqakv)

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
        self.wq_b_t = make_t_pair(self.wq_b)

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
        self.wo_b_t = make_t_pair(self.wo_b)

        self.w1 = None
        self.w3 = None
        self.w2 = None
        if raw.has_shared_expert_lora() and shexp_local_inter is None:
            raise RuntimeError(
                "LayerLoRA has shared_experts weights, but shared_experts module is absent."
            )
        if shexp_local_inter is not None and shexp_local_inter > 0:
            m_rank = tp_rank if moe_shard_rank is None else moe_shard_rank
            stride = (
                shexp_padded_stride
                if (shexp_padded_stride is not None and shexp_padded_stride > 0)
                else shexp_local_inter
            )
            s0 = m_rank * stride
            s1 = s0 + shexp_local_inter
            if raw.w1 is not None:
                self.w1 = (
                    mv_a(raw.w1[0]),
                    mv_b(slice_column_range(raw.w1[1], s0, s1)),
                )
            if raw.w3 is not None:
                self.w3 = (
                    mv_a(raw.w3[0]),
                    mv_b(slice_column_range(raw.w3[1], s0, s1)),
                )
            if raw.w2 is not None:
                self.w2 = (
                    mv_a(slice_row_range(raw.w2[0], s0, s1)),
                    mv_b(raw.w2[1]),
                )
        self.w2_t = make_t_pair(self.w2)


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
            candidates.append(
                base / f"mtp_main_proj_folded_fp8_t{cfg.depth}_cd.safetensors"
            )
        candidates.append(base / f"mtp_main_proj_folded_fp8_t{cfg.depth}.safetensors")
        candidates.append(base / "mtp_main_proj_folded_fp8.safetensors")

    chosen = next((c for c in candidates if c.is_file()), None)
    if chosen is None:
        return None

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
        raise ValueError(
            f"{delta_path}: expected ('mtp_main_proj_a', 'mtp_main_proj_b') "
            f"or ('lora_a', 'lora_b'), got {sorted(tensors.keys())}"
        )
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(
            f"{delta_path}: expected 2D factors, got a={tuple(a.shape)}, b={tuple(b.shape)}"
        )
    if (
        a.shape[1] == in_features
        and b.shape[0] == out_features
        and a.shape[0] == b.shape[1]
    ):
        a_t = a.to(dtype=torch.float32).t()
        b_t = b.to(dtype=torch.float32).t()
    elif (
        a.shape[0] == in_features
        and b.shape[1] == out_features
        and a.shape[1] == b.shape[0]
    ):
        a_t = a.to(dtype=torch.float32)
        b_t = b.to(dtype=torch.float32)
    else:
        raise ValueError(
            f"{delta_path}: factor shapes a={tuple(a.shape)}, b={tuple(b.shape)} "
            f"incompatible with main_proj (in={in_features}, out={out_features})"
        )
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
            attn_shard_rank = int(getattr(attn, "_attn_shard_rank", tp_rank))
            padded_groups = getattr(attn, "_padded_local_groups", attn.n_local_groups)
            group_start = attn_shard_rank * padded_groups
            group_count = attn.n_local_groups
            heads_per_group = getattr(
                attn,
                "_heads_per_group",
                attn.n_local_heads // group_count if group_count else 8,
            )
            ffn = getattr(layer, "ffn", None)
            shexp = getattr(ffn, "shared_experts", None)
            shexp_local_inter = (
                shexp.gate_up_proj.output_size_per_partition // 2
                if shexp is not None
                else None
            )
            moe_shard_rank = int(getattr(ffn, "_moe_shard_rank", tp_rank))
            padded_per_rank = int(getattr(ffn, "padded_intermediate_per_rank", 0) or 0)
            n_shared = int(getattr(ffn, "n_shared_experts", 0) or 0)
            shexp_padded_stride = (
                padded_per_rank * n_shared
                if (padded_per_rank > 0 and n_shared > 0)
                else shexp_local_inter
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
                moe_shard_rank=moe_shard_rank,
                shexp_padded_stride=shexp_padded_stride,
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
            f"spark_ds41 loop-tilelang bound on tp_rank={tp_rank}/{tp_size} device={device} "
            f"(depth={cfg.depth} zero={cfg.zero} cd_omega={cfg.cd_omega:.3f} "
            f"cd_ref={cfg.cd_ref} anchor_only={cfg.anchor_only} anchor_1pass={cfg.anchor_1pass} "
            f"reuse_topk={cfg.reuse_topk} core=[{bundle.core_start},{bundle.core_end}) "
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
            "spark_ds41 loop-tilelang enabled: dir=%s depth=%d zero=%s cd_omega=%.3f "
            "cd_ref=%s anchor_only=%s anchor_1pass=%s reuse_topk=%s core=[%d,%d) "
            "trained_passes=%d scale=%.3f control=%s",
            cfg.loop_dir,
            cfg.depth,
            cfg.zero,
            cfg.cd_omega,
            cfg.cd_ref,
            cfg.anchor_only,
            cfg.anchor_1pass,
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
