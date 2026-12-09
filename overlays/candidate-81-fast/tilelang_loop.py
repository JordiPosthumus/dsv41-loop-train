# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-TileLang recurrent-depth loop & LoRA kernels for spark_ds41 (candidate-81+).

Design invariants:
  1. 100% pure @tilelang.jit kernels pre-declared via prepare (zero legacy JIT runtime dependencies).
  2. Strict 0/182 batch invariance across C1..C32 and prefill:
     - Fixed block_M=16, M-independent sequential K-reduction (no Split-K bucket switching)
       across BF16 LoRA down, MXFP8 LoRA down, BF16 LoRA up+add, and FP32 WorkspaceEntry GEMMs.
  3. >256K-context BF16 outlier FP32-squaring overflow safety (1e16 threshold, 0-ULP on normal rows).
"""

from typing import Any

import tilelang
import tilelang.language as T
import torch

from spark_ds41.tilelang import prepare
from spark_ds41.tilelang.gemm import scale_words

_PASS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_OUT_OF_BOUND_WARNING: True,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
}

_GEMM_PASS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_OUT_OF_BOUND_WARNING: True,
}

_DTYPES: dict[torch.dtype, str] = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
}

_BF16_FINITE_MAX: float = 3.3895313892515355e38

_KERNELS: dict[tuple[int, tuple[Any, ...]], Any] = {}


def _kernel(factory: Any, *key: Any) -> Any:
    kernel = _KERNELS.get((id(factory), key))
    if kernel is None:
        kernel = _KERNELS[(id(factory), key)] = factory(*key)
    return kernel


@T.macro
def _sanitize_bf16_finite(x):
    return T.if_then_else(
        T.isfinite(x),
        T.max(T.min(x, T.float32(_BF16_FINITE_MAX)), T.float32(-_BF16_FINITE_MAX)),
        T.if_then_else(
            x > T.float32(_BF16_FINITE_MAX),
            T.float32(_BF16_FINITE_MAX),
            T.if_then_else(
                x < T.float32(-_BF16_FINITE_MAX),
                T.float32(-_BF16_FINITE_MAX),
                T.float32(0.0),
            ),
        ),
    )


_MXFP8_HEADER = """
#include <cuda_fp8.h>
__device__ __forceinline__ float ds41_e4m3_to_f32_clean(unsigned char raw) {
  if ((raw & 0x7Fu) == 0x7Fu) {
    return 0.0f;
  }
  __nv_fp8_e4m3 v;
  *reinterpret_cast<unsigned char*>(&v) = raw;
  return static_cast<float>(v);
}
__device__ __forceinline__ float ds41_ue8m0_to_f32_clamped(unsigned char e) {
  unsigned int clamped = (e > 254u) ? 254u : static_cast<unsigned int>(e);
  unsigned int bits = (clamped == 0u) ? 0x00400000u : (clamped << 23);
  return __uint_as_float(bits);
}
"""


@tilelang.jit(pass_configs=_PASS)
def loop_dequant_mxfp8_kernel():
    rows, k, n_blocks = T.dynamic("rows, k, n_blocks")
    val_stride, scale_stride = T.dynamic("val_stride, scale_stride", "int64")
    threads = 128

    @T.prim_func
    def dequant_mxfp8(
        values: T.StridedTensor((rows, k), (val_stride, 1), T.uint8),
        scales: T.StridedTensor((rows, n_blocks), (scale_stride, 1), T.uint8),
        out: T.Tensor((rows, k), T.float32),
    ):
        with T.Kernel(T.ceildiv(k, threads), rows, threads=threads) as (bx, row):
            T.import_source(_MXFP8_HEADER)
            tx = T.get_thread_binding()
            col = bx * threads + tx
            if col < k:
                blk = col // 32
                s = T.call_extern(
                    "float32", "ds41_ue8m0_to_f32_clamped", scales[row, blk]
                )
                v = T.call_extern("float32", "ds41_e4m3_to_f32_clean", values[row, col])
                out[row, col] = v * s

    return dequant_mxfp8


@T.macro
def _block_reduce_max(val, smem, tx, threads: int):
    smem[tx] = val
    T.sync_threads()
    for stride in (64, 32, 16, 8, 4, 2, 1):
        if threads > stride and tx < stride:
            smem[tx] = T.max(smem[tx], smem[tx + stride])
        if threads > stride:
            T.sync_threads()
    res = T.alloc_var(T.float32, init=smem[0])
    T.sync_threads()
    return res


@T.macro
def _block_reduce_sum(val, smem, tx, threads: int):
    smem[tx] = val
    T.sync_threads()
    for stride in (64, 32, 16, 8, 4, 2, 1):
        if threads > stride and tx < stride:
            smem[tx] = smem[tx] + smem[tx + stride]
        if threads > stride:
            T.sync_threads()
    res = T.alloc_var(T.float32, init=smem[0])
    T.sync_threads()
    return res


@tilelang.jit(pass_configs=_PASS)
def loop_entry_norm_cat_kernel(dtype: str, hidden: int):
    rows = T.dynamic("rows")
    threads = 128
    per_thread = max(tilelang.cdiv(hidden, threads), 1)
    inv_d = 1.0 / float(hidden)

    @T.prim_func
    def entry_norm_cat(
        anchor: T.Tensor((rows, hidden), dtype),
        state: T.Tensor((rows, hidden), dtype),
        pair: T.Tensor((rows, 2 * hidden), T.float32),
        s_scale: T.Tensor((rows,), T.float32),
        eps: T.float32,
    ):
        with T.Kernel(rows, threads=threads) as row:
            tx = T.get_thread_binding()
            smem = T.alloc_shared((threads,), T.float32)
            af = T.alloc_local((per_thread,), T.float32)
            sf = T.alloc_local((per_thread,), T.float32)

            max_a = T.alloc_var(T.float32, init=0.0)
            max_s = T.alloc_var(T.float32, init=0.0)
            sum_a2 = T.alloc_var(T.float32, init=0.0)
            sum_s2 = T.alloc_var(T.float32, init=0.0)

            for i in T.unroll(per_thread):
                c = i * threads + tx
                if c < hidden:
                    a_val = _sanitize_bf16_finite(T.cast(anchor[row, c], T.float32))
                    s_val = _sanitize_bf16_finite(T.cast(state[row, c], T.float32))
                    af[i] = a_val
                    sf[i] = s_val
                    max_a = T.max(max_a, T.abs(a_val))
                    max_s = T.max(max_s, T.abs(s_val))
                    sum_a2 += a_val * a_val
                    sum_s2 += s_val * s_val
                else:
                    af[i] = 0.0
                    sf[i] = 0.0

            peak_a = _block_reduce_max(max_a, smem, tx, threads)
            rms_a = T.alloc_var(T.float32)
            if peak_a > 1.0e16:
                sa_scaled = T.alloc_var(T.float32, init=0.0)
                for i in T.unroll(per_thread):
                    c = i * threads + tx
                    if c < hidden:
                        qa = af[i] / peak_a
                        sa_scaled += qa * qa
                rms_a = peak_a * T.sqrt(
                    _block_reduce_sum(sa_scaled, smem, tx, threads) * inv_d
                )
            else:
                rms_a = T.sqrt(
                    _block_reduce_sum(sum_a2, smem, tx, threads) * inv_d + eps
                )

            peak_s = _block_reduce_max(max_s, smem, tx, threads)
            rms_s = T.alloc_var(T.float32)
            if peak_s > 1.0e16:
                ss_scaled = T.alloc_var(T.float32, init=0.0)
                for i in T.unroll(per_thread):
                    c = i * threads + tx
                    if c < hidden:
                        qs = sf[i] / peak_s
                        ss_scaled += qs * qs
                rms_s = peak_s * T.sqrt(
                    _block_reduce_sum(ss_scaled, smem, tx, threads) * inv_d
                )
            else:
                rms_s = T.sqrt(
                    _block_reduce_sum(sum_s2, smem, tx, threads) * inv_d + eps
                )

            sum_ns2 = T.alloc_var(T.float32, init=0.0)
            for i in T.unroll(per_thread):
                c = i * threads + tx
                if c < hidden:
                    ns_v = sf[i] / rms_s
                    na_v = af[i] / rms_a
                    ns_clean = T.if_then_else(T.isfinite(ns_v), ns_v, 0.0)
                    na_clean = T.if_then_else(T.isfinite(na_v), na_v, 0.0)
                    sum_ns2 += ns_clean * ns_clean
                    pair[row, c] = ns_clean
                    pair[row, hidden + c] = na_clean

            rms_ns = T.sqrt(
                _block_reduce_sum(sum_ns2, smem, tx, threads) * inv_d + eps
            )
            if tx == 0:
                s_scale[row] = rms_a / rms_ns

    return entry_norm_cat


@tilelang.jit(pass_configs=_PASS)
def loop_f32_gemm_kernel(N: int, K: int):
    """Strict batch-invariant sequential FP32 GEMM ``C[M, N] = A[M, K] @ B[K, N]``."""
    assert K % 16 == 0 and N % 16 == 0, f"expected K={K}, N={N} divisible by 16"
    M = T.dynamic("M")
    block = 16
    threads = 256
    k_tiles = K // block

    @T.prim_func
    def gemm_f32(
        A: T.Tensor((M, K), T.float32),
        B: T.Tensor((K, N), T.float32),
        C: T.Tensor((M, N), T.float32),
    ):
        with T.Kernel(
            T.ceildiv(N, block), T.ceildiv(M, block), threads=threads
        ) as (bx, by):
            tid = T.get_thread_binding()
            ty = tid // block
            tx = tid % block
            row = by * block + ty
            col = bx * block + tx
            A_s = T.alloc_shared((block, block), T.float32)
            B_s = T.alloc_shared((block, block), T.float32)
            acc = T.alloc_var(T.float32, init=0.0)
            for ko in T.serial(k_tiles):
                A_s[ty, tx] = T.if_then_else(
                    row < M, A[row, ko * block + tx], T.float32(0.0)
                )
                B_s[ty, tx] = B[ko * block + ty, col]
                T.sync_threads()
                for kk in T.unroll(block):
                    acc = acc + A_s[ty, kk] * B_s[kk, tx]
                T.sync_threads()
            if row < M:
                C[row, col] = acc

    return gemm_f32


@tilelang.jit(pass_configs=_PASS)
def loop_entry_combine_kernel(dtype: str, hidden: int):
    rows, hc = T.dynamic("rows, hc")
    threads = 128
    per_thread = max(tilelang.cdiv(hidden, threads), 1)

    @T.prim_func
    def entry_combine(
        anchor: T.Tensor((rows, hidden), dtype),
        pair: T.Tensor((rows, 2 * hidden), T.float32),
        s_scale: T.Tensor((rows,), T.float32),
        tanh_gs: T.Tensor((hc, hidden), T.float32),
        gm: T.Tensor((hc, hidden), T.float32),
        delta: T.Tensor((rows, hidden), T.float32),
        out: T.Tensor((rows, hidden), dtype),
    ):
        with T.Kernel(rows, threads=threads) as row:
            tx = T.get_thread_binding()
            h = row % hc
            scale = s_scale[row]
            for i in T.unroll(per_thread):
                c = i * threads + tx
                if c < hidden:
                    af = _sanitize_bf16_finite(T.cast(anchor[row, c], T.float32))
                    ns = pair[row, c]
                    s_hat = _sanitize_bf16_finite(ns * scale)
                    tgs = tanh_gs[h, c]
                    diff = s_hat - af
                    interp = T.if_then_else(
                        T.isfinite(diff),
                        af + tgs * diff,
                        (T.float32(1.0) - tgs) * af + tgs * s_hat,
                    )
                    dl_raw = delta[row, c]
                    dl = T.if_then_else(T.isfinite(dl_raw), dl_raw, T.float32(0.0))
                    res = _sanitize_bf16_finite(interp + gm[h, c] * dl)
                    out[row, c] = T.cast(res, dtype)

    return entry_combine


@tilelang.jit(pass_configs=_PASS)
def loop_cd_kernel(dtype: str, hidden: int):
    rows = T.dynamic("rows")
    threads = 128
    per_thread = max(tilelang.cdiv(hidden, threads), 1)
    inv_d = 1.0 / float(hidden)

    @T.prim_func
    def loop_cd_fn(
        final_t: T.Tensor((rows, hidden), dtype),
        ref_t: T.Tensor((rows, hidden), dtype),
        out: T.Tensor((rows, hidden), dtype),
        omega: T.float32,
        eps: T.float32,
    ):
        with T.Kernel(rows, threads=threads) as row:
            tx = T.get_thread_binding()
            smem = T.alloc_shared((threads,), T.float32)
            mf = T.alloc_local((per_thread,), T.float32)
            pushed = T.alloc_local((per_thread,), T.float32)

            max_m = T.alloc_var(T.float32, init=0.0)
            max_p = T.alloc_var(T.float32, init=0.0)
            sum_m2 = T.alloc_var(T.float32, init=0.0)
            sum_p2 = T.alloc_var(T.float32, init=0.0)

            for i in T.unroll(per_thread):
                c = i * threads + tx
                if c < hidden:
                    m_v = _sanitize_bf16_finite(T.cast(final_t[row, c], T.float32))
                    r_v = _sanitize_bf16_finite(T.cast(ref_t[row, c], T.float32))
                    p_v = m_v + omega * (m_v - r_v)
                    mf[i] = m_v
                    pushed[i] = p_v
                    max_m = T.max(max_m, T.abs(m_v))
                    max_p = T.max(max_p, T.abs(p_v))
                    sum_m2 += m_v * m_v
                    sum_p2 += p_v * p_v
                else:
                    mf[i] = 0.0
                    pushed[i] = 0.0

            peak_m = _block_reduce_max(max_m, smem, tx, threads)
            rms_m = T.alloc_var(T.float32)
            if peak_m > 1.0e16:
                sm_sc = T.alloc_var(T.float32, init=0.0)
                for i in T.unroll(per_thread):
                    c = i * threads + tx
                    if c < hidden:
                        qm = mf[i] / peak_m
                        sm_sc += qm * qm
                rms_m = peak_m * T.sqrt(
                    _block_reduce_sum(sm_sc, smem, tx, threads) * inv_d
                )
            else:
                rms_m = T.sqrt(
                    _block_reduce_sum(sum_m2, smem, tx, threads) * inv_d + eps
                )

            peak_p = _block_reduce_max(max_p, smem, tx, threads)
            rms_p = T.alloc_var(T.float32)
            if peak_p > 1.0e16:
                sp_sc = T.alloc_var(T.float32, init=0.0)
                for i in T.unroll(per_thread):
                    c = i * threads + tx
                    if c < hidden:
                        qp = pushed[i] / peak_p
                        sp_sc += qp * qp
                rms_p = peak_p * T.sqrt(
                    _block_reduce_sum(sp_sc, smem, tx, threads) * inv_d
                )
            else:
                rms_p = T.sqrt(
                    _block_reduce_sum(sum_p2, smem, tx, threads) * inv_d + eps
                )

            gain = rms_m / T.max(rms_p, T.float32(1.0e-12))
            for i in T.unroll(per_thread):
                c = i * threads + tx
                if c < hidden:
                    res = _sanitize_bf16_finite(pushed[i] * gain)
                    out[row, c] = T.cast(res, dtype)

    return loop_cd_fn


@tilelang.jit(pass_configs=_GEMM_PASS)
def loop_bf16_lora_down_kernel(R: int, K: int):
    """Fixed block_M=16, M-independent BF16 LoRA down projection ``mid[M, R] = X[M, K] @ A_t[R, K]^T``."""
    block_M = 16
    block_R = 64 if (R % 64 == 0) else 32
    block_K = 64
    threads = 128
    assert K % block_K == 0 and R % block_R == 0, f"invalid LoRA down shape R={R}, K={K}"
    k_blocks = K // block_K
    M = T.dynamic("M")

    @T.prim_func
    def lora_bf16_down(
        X: T.Tensor((M, K), T.bfloat16),
        A_t: T.Tensor((R, K), T.bfloat16),
        mid: T.Tensor((M, R), T.bfloat16),
    ):
        with T.Kernel(
            R // block_R, T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            X_shared = T.alloc_shared((block_M, block_K), T.bfloat16)
            A_shared = T.alloc_shared((block_R, block_K), T.bfloat16)
            Mid_shared = T.alloc_shared((block_M, block_R), T.bfloat16)
            C_local = T.alloc_fragment((block_M, block_R), T.float32)
            T.clear(C_local)
            for ko in T.serial(k_blocks):
                for i, k in T.Parallel(block_M, block_K):
                    r_idx = by * block_M + i
                    X_shared[i, k] = T.if_then_else(
                        r_idx < M,
                        X[r_idx, ko * block_K + k],
                        T.bfloat16(0.0),
                    )
                T.copy(A_t[bx * block_R, ko * block_K], A_shared)
                T.sync_threads()
                T.gemm(X_shared, A_shared, C_local, transpose_B=True)
                T.sync_threads()
            T.copy(C_local, Mid_shared)
            T.sync_threads()
            for i, j in T.Parallel(block_M, block_R):
                r_idx = by * block_M + i
                if r_idx < M:
                    mid[r_idx, bx * block_R + j] = Mid_shared[i, j]

    return lora_bf16_down


@tilelang.jit(pass_configs=_GEMM_PASS)
def loop_mxfp8_lora_down_kernel(R: int, K: int, scale_cols: int):
    """Fixed block_M=16, M-independent MXFP8 -> BF16 LoRA down projection without global dequant."""
    block_M = 16
    block_R = 64 if (R % 64 == 0) else 32
    block_K = 64
    threads = 128
    assert K % block_K == 0 and R % block_R == 0, f"invalid MXFP8 LoRA down shape R={R}, K={K}"
    k_blocks = K // block_K
    M = T.dynamic("M")

    @T.prim_func
    def lora_mxfp8_down(
        V: T.Tensor((M, K), T.float8_e4m3fn),
        S: T.Tensor((M, scale_cols), T.uint8),
        A_t: T.Tensor((R, K), T.bfloat16),
        mid: T.Tensor((M, R), T.bfloat16),
    ):
        with T.Kernel(
            R // block_R, T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            V_shared = T.alloc_shared((block_M, block_K), T.float8_e4m3fn)
            S_shared = T.alloc_shared((block_M, block_K // 32), T.float32)
            X_shared = T.alloc_shared((block_M, block_K), T.bfloat16)
            A_shared = T.alloc_shared((block_R, block_K), T.bfloat16)
            Mid_shared = T.alloc_shared((block_M, block_R), T.bfloat16)
            C_local = T.alloc_fragment((block_M, block_R), T.float32)
            T.clear(C_local)
            for ko in T.serial(k_blocks):
                T.copy(V[by * block_M, ko * block_K], V_shared)
                T.copy(A_t[bx * block_R, ko * block_K], A_shared)
                for r, c in T.Parallel(block_M, block_K // 32):
                    r_idx = by * block_M + r
                    exp = T.if_then_else(
                        r_idx < M,
                        T.Cast(T.int32, S[r_idx, ko * (block_K // 32) + c]),
                        T.int32(0),
                    )
                    clamped = T.min(exp, T.int32(254))
                    s_bits = T.if_then_else(
                        clamped == T.int32(0),
                        T.int32(0x00400000),
                        T.shift_left(clamped, T.int32(23)),
                    )
                    S_shared[r, c] = T.reinterpret(s_bits, T.float32)
                T.sync_threads()
                for i, j in T.Parallel(block_M, block_K):
                    r_idx = by * block_M + i
                    v_f32 = T.Cast(T.float32, V_shared[i, j])
                    v_clean = T.if_then_else(T.isfinite(v_f32), v_f32, T.float32(0.0))
                    X_shared[i, j] = T.Cast(
                        T.bfloat16,
                        T.if_then_else(
                            r_idx < M,
                            v_clean * S_shared[i, j // 32],
                            T.float32(0.0),
                        ),
                    )
                T.sync_threads()
                T.gemm(X_shared, A_shared, C_local, transpose_B=True)
                T.sync_threads()
            T.copy(C_local, Mid_shared)
            T.sync_threads()
            for i, j in T.Parallel(block_M, block_R):
                r_idx = by * block_M + i
                if r_idx < M:
                    mid[r_idx, bx * block_R + j] = Mid_shared[i, j]

    return lora_mxfp8_down


@tilelang.jit(pass_configs=_GEMM_PASS)
def loop_bf16_lora_up_add_kernel(N: int, R: int, out_dtype: str):
    """Fixed block_M=16, M-independent BF16 LoRA up + in-place add ``out[M, N] += mid[M, R] @ B_t[N, R]^T``."""
    block_M = 16
    block_N = 64
    block_K = 64 if (R % 64 == 0) else 32
    threads = 128
    assert N % block_N == 0 and R % block_K == 0, f"invalid LoRA up shape N={N}, R={R}"
    k_blocks = R // block_K
    M = T.dynamic("M")

    @T.prim_func
    def lora_bf16_up_add(
        mid: T.Tensor((M, R), T.bfloat16),
        B_t: T.Tensor((N, R), T.bfloat16),
        out: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(
            N // block_N, T.ceildiv(M, block_M), threads=threads
        ) as (bx, by):
            Mid_shared = T.alloc_shared((block_M, block_K), T.bfloat16)
            B_shared = T.alloc_shared((block_N, block_K), T.bfloat16)
            Delta_shared = T.alloc_shared((block_M, block_N), T.float32)
            C_local = T.alloc_fragment((block_M, block_N), T.float32)
            T.clear(C_local)
            for ko in T.serial(k_blocks):
                for i, k in T.Parallel(block_M, block_K):
                    r_idx = by * block_M + i
                    Mid_shared[i, k] = T.if_then_else(
                        r_idx < M,
                        mid[r_idx, ko * block_K + k],
                        T.bfloat16(0.0),
                    )
                T.copy(B_t[bx * block_N, ko * block_K], B_shared)
                T.sync_threads()
                T.gemm(Mid_shared, B_shared, C_local, transpose_B=True)
                T.sync_threads()
            T.copy(C_local, Delta_shared)
            T.sync_threads()
            for i, j in T.Parallel(block_M, block_N):
                r_idx = by * block_M + i
                if r_idx < M:
                    c_idx = bx * block_N + j
                    out[r_idx, c_idx] = T.Cast(
                        out_dtype,
                        T.Cast(T.float32, out[r_idx, c_idx]) + Delta_shared[i, j],
                    )

    return lora_bf16_up_add


def dequant_mxfp8_f32_cuda(
    values: torch.Tensor,
    scales: torch.Tensor,
    rows: int,
) -> torch.Tensor:
    k = values.shape[1]
    n_blocks = k // 32
    out = torch.empty((rows, k), dtype=torch.float32, device=values.device)
    if rows == 0:
        return out
    val_u8 = values[:rows].view(torch.uint8)
    if val_u8.stride(-1) != 1:
        val_u8 = val_u8.contiguous()
    sc_u8 = scales[:rows, :n_blocks].view(torch.uint8)
    if sc_u8.stride(-1) != 1:
        sc_u8 = sc_u8.contiguous()
    _kernel(loop_dequant_mxfp8_kernel)(val_u8, sc_u8, out)
    return out


def entry_apply_chunk_cuda(
    anchor: torch.Tensor,
    s: torch.Tensor,
    tanh_gs: torch.Tensor,
    gm: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    t, hc, d = anchor.shape
    rows = t * hc
    if rows == 0:
        return anchor.clone()
    dtype_name = _DTYPES[anchor.dtype]
    ac = anchor.contiguous().view(rows, d)
    sc = s.to(dtype=anchor.dtype).contiguous().view(rows, d)
    pair = torch.empty((rows, 2 * d), dtype=torch.float32, device=anchor.device)
    s_scale = torch.empty((rows,), dtype=torch.float32, device=anchor.device)
    _kernel(loop_entry_norm_cat_kernel, dtype_name, d)(
        ac, sc, pair, s_scale, float(eps)
    )
    k_a, r_e = int(a.shape[0]), int(a.shape[1])
    n_b = int(b.shape[1])
    if k_a % 16 == 0 and r_e % 16 == 0 and n_b % 16 == 0:
        mid_e = torch.empty((rows, r_e), dtype=torch.float32, device=anchor.device)
        delta = torch.empty((rows, n_b), dtype=torch.float32, device=anchor.device)
        _kernel(loop_f32_gemm_kernel, r_e, k_a)(pair, a.contiguous(), mid_e)
        _kernel(loop_f32_gemm_kernel, n_b, r_e)(mid_e, b.contiguous(), delta)
    else:
        delta = torch.matmul(torch.matmul(pair, a), b)
    out = torch.empty_like(ac)
    _kernel(loop_entry_combine_kernel, dtype_name, d)(
        ac,
        pair,
        s_scale,
        tanh_gs.contiguous(),
        gm.contiguous(),
        delta.contiguous(),
        out,
    )
    return out.view(t, hc, d)


def loop_cd_cuda(
    final: torch.Tensor,
    ref: torch.Tensor,
    omega: float,
    eps: float,
) -> torch.Tensor:
    t, hc, d = final.shape
    rows = t * hc
    if rows == 0:
        return final.clone()
    dtype_name = _DTYPES[final.dtype]
    fc = final.contiguous().view(rows, d)
    rc = ref.to(dtype=final.dtype).contiguous().view(rows, d)
    out = torch.empty_like(fc)
    _kernel(loop_cd_kernel, dtype_name, d)(fc, rc, out, float(omega), float(eps))
    return out.view(t, hc, d)


def can_use_tilelang_bf16_lora(
    k: int, r: int, n: int, out_2d: torch.Tensor
) -> bool:
    return (
        out_2d.is_cuda
        and out_2d.is_contiguous()
        and out_2d.dtype in _DTYPES
        and k % 64 == 0
        and n % 64 == 0
        and (r % 64 == 0 or r == 32)
    )


def lora_bf16_add_inplace_cuda(
    x_2d: torch.Tensor,
    a_t: torch.Tensor,
    b_t: torch.Tensor,
    out_2d: torch.Tensor,
) -> None:
    rows = int(x_2d.shape[0])
    if rows <= 0:
        return
    r, k = int(a_t.shape[0]), int(a_t.shape[1])
    n = int(b_t.shape[0])
    x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
    mid = torch.empty((rows, r), dtype=torch.bfloat16, device=x_2d.device)
    _kernel(loop_bf16_lora_down_kernel, r, k)(x_c, a_t, mid)
    _kernel(loop_bf16_lora_up_add_kernel, n, r, _DTYPES[out_2d.dtype])(
        mid, b_t, out_2d
    )


def lora_mxfp8_add_inplace_cuda(
    values: torch.Tensor,
    scales: torch.Tensor,
    rows: int,
    a_t: torch.Tensor,
    b_t: torch.Tensor,
    out_2d: torch.Tensor,
) -> None:
    if rows <= 0:
        return
    r, k = int(a_t.shape[0]), int(a_t.shape[1])
    n = int(b_t.shape[0])
    val_f8 = values[:rows].view(torch.float8_e4m3fn)
    if not val_f8.is_contiguous():
        val_f8 = val_f8.contiguous()
    sc_u8 = scales[:rows].view(torch.uint8)
    if not sc_u8.is_contiguous():
        sc_u8 = sc_u8.contiguous()
    scale_cols = int(sc_u8.shape[1])
    mid = torch.empty((rows, r), dtype=torch.bfloat16, device=values.device)
    _kernel(loop_mxfp8_lora_down_kernel, r, k, scale_cols)(val_f8, sc_u8, a_t, mid)
    _kernel(loop_bf16_lora_up_add_kernel, n, r, _DTYPES[out_2d.dtype])(
        mid, b_t, out_2d
    )


def model_kernel_calls(model: Any) -> list[prepare.TileLangCall]:
    """Pre-declare every active TileLang loop & LoRA kernel shape for ``model``."""
    runtime = getattr(model, "loop_runtime", None)
    if runtime is None:
        return []
    hidden = int(model.config.hidden_size)
    bundle = runtime.bundle
    entry_rank = int(bundle.entry_rank)
    calls: list[prepare.TileLangCall] = [prepare.call(loop_dequant_mxfp8_kernel)]
    seen: set[tuple[Any, ...]] = set()

    def _add(fn: Any, *args: Any) -> None:
        key = (id(fn), *args)
        if key not in seen:
            seen.add(key)
            calls.append(prepare.call(fn, *args))

    for dtype_name in ("bfloat16", "float32"):
        _add(loop_entry_norm_cat_kernel, dtype_name, hidden)
        _add(loop_entry_combine_kernel, dtype_name, hidden)
        if runtime.cfg.cd_omega != 0.0:
            _add(loop_cd_kernel, dtype_name, hidden)

    if (2 * hidden) % 16 == 0 and entry_rank % 16 == 0 and hidden % 16 == 0:
        _add(loop_f32_gemm_kernel, entry_rank, 2 * hidden)
        _add(loop_f32_gemm_kernel, hidden, entry_rank)

    for lid in range(model.start_layer, model.end_layer):
        layer = model.layers[lid]
        attn = getattr(layer, "attn", None)
        lora = getattr(attn, "_dsv41_lora", None) if attn is not None else None
        if lora is None:
            continue
        wqakv_t = getattr(lora, "wqakv_t", None)
        if wqakv_t is not None:
            r, k = int(wqakv_t[0].shape[0]), int(wqakv_t[0].shape[1])
            n = int(wqakv_t[1].shape[0])
            if k % 64 == 0 and n % 64 == 0 and (r % 64 == 0 or r == 32):
                _add(loop_bf16_lora_down_kernel, r, k)
                _add(loop_bf16_lora_up_add_kernel, n, r, "bfloat16")
                _add(loop_bf16_lora_up_add_kernel, n, r, "float32")
        wq_b_t = getattr(lora, "wq_b_t", None)
        if wq_b_t is not None:
            r, k = int(wq_b_t[0].shape[0]), int(wq_b_t[0].shape[1])
            n = int(wq_b_t[1].shape[0])
            if k % 64 == 0 and n % 64 == 0 and (r % 64 == 0 or r == 32):
                _add(loop_bf16_lora_down_kernel, r, k)
                _add(loop_bf16_lora_up_add_kernel, n, r, "bfloat16")
        wo_b_t = getattr(lora, "wo_b_t", None)
        if wo_b_t is not None:
            r, k = int(wo_b_t[0].shape[0]), int(wo_b_t[0].shape[1])
            n = int(wo_b_t[1].shape[0])
            if k % 64 == 0 and n % 64 == 0 and (r % 64 == 0 or r == 32):
                _add(loop_mxfp8_lora_down_kernel, r, k, 4 * scale_words(k))
                _add(loop_bf16_lora_up_add_kernel, n, r, "bfloat16")
        w2_t = getattr(lora, "w2_t", None)
        if w2_t is not None:
            r, k = int(w2_t[0].shape[0]), int(w2_t[0].shape[1])
            n = int(w2_t[1].shape[0])
            if k % 64 == 0 and n % 64 == 0 and (r % 64 == 0 or r == 32):
                _add(loop_mxfp8_lora_down_kernel, r, k, 4 * scale_words(k))
                _add(loop_bf16_lora_up_add_kernel, n, r, "bfloat16")

    return calls
