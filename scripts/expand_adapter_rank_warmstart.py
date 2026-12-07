#!/usr/bin/env python3
"""Function-Preserving Orthogonal Rank Expansion (`Net2WiderLoRA`) for `sushi-dsv41-loop-v1`.

Expands an existing trained recurrent-depth loop adapter (e.g. `adapter-candidate-6`,
`lora_rank=32, entry_rank=64`) into a wider-rank warm-start bundle (e.g. `lora_rank=64,
entry_rank=128`) while preserving exact Step-0 function equivalence (`0`-ULP delta):

  - For every LoRA pair `(A_old [K, r], B_old [r, N])` (with `lora_scale` held constant):
      `A_new = [A_old, A_perp]`  (`[K, R]`), where `A_perp` (`[K, R - r]`) is QR-projected
      strictly orthogonal to `col(A_old)` (`A_old^T A_perp = 0`) and RMS-matched to `A_old`.
      `B_new = [B_old; 0]`       (`[R, N]`), so `A_new @ B_new == A_old @ B_old` identically,
      while Step-1 gradients `dL/dB_bottom = A_perp^T (X^T dL/dY)` immediately span the
      orthogonal residual subspace!
  - Identical expansion on `WorkspaceEntry` (`a: [2*D, r_e] -> [2*D, R_e]`,
    `b: [r_e, D] -> [R_e, D]`), preserving 4-stream untied `gs` and `gm` gates verbatim.

License: MIT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expand_pair_orthogonal(
    a_old_t: torch.Tensor,
    b_old_t: torch.Tensor,
    new_rank: int,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Expand `(A_old [in_dim, r_old], B_old [r_old, out_dim])` to `new_rank` in FP64 -> FP32."""
    in_dim, r_old = a_old_t.shape
    r_b, out_dim = b_old_t.shape
    if r_b != r_old:
        raise ValueError(f"Mismatched A/B rank: {a_old_t.shape} vs {b_old_t.shape}")
    if new_rank < r_old:
        raise ValueError(f"new_rank ({new_rank}) must be >= old rank ({r_old})")
    if new_rank == r_old:
        return a_old_t.clone(), b_old_t.clone(), {"max_diff": 0.0, "max_orth_dot": 0.0}

    extra = new_rank - r_old
    a64 = a_old_t.to(torch.float64).numpy()
    b64 = b_old_t.to(torch.float64).numpy()

    # Orthonormal basis Q_old for col(A_old)
    q_old, _ = np.linalg.qr(a64, mode="reduced")
    raw = rng.standard_normal((in_dim, extra)).astype(np.float64)
    # Project strictly orthogonal to Q_old twice (modified Gram-Schmidt / CGS2)
    raw = raw - q_old @ (q_old.T @ raw)
    raw = raw - q_old @ (q_old.T @ raw)
    q_perp, _ = np.linalg.qr(raw, mode="reduced")

    # Match per-element RMS of A_old (fallback to 1/sqrt(in_dim) if A_old is zero)
    target_rms = float(np.sqrt(np.mean(a64 * a64)))
    if target_rms < 1e-8:
        target_rms = float(1.0 / np.sqrt(in_dim))
    cur_rms = float(np.sqrt(np.mean(q_perp * q_perp)))
    a_perp = q_perp * (target_rms / max(cur_rms, 1e-12))

    a_new_f32 = np.concatenate([a64.astype(np.float32), a_perp.astype(np.float32)], axis=1)
    b_zeros = np.zeros((extra, out_dim), dtype=np.float32)
    b_new_f32 = np.concatenate([b64.astype(np.float32), b_zeros], axis=0)

    a_out = torch.from_numpy(a_new_f32).to(dtype=a_old_t.dtype)
    b_out = torch.from_numpy(b_new_f32).to(dtype=b_old_t.dtype)

    # Verify exact 0-ULP Step-0 product equivalence and orthogonality
    prod_old = a_old_t.to(torch.float32) @ b_old_t.to(torch.float32)
    prod_new = a_out.to(torch.float32) @ b_out.to(torch.float32)
    max_diff = float((prod_old - prod_new).abs().max().item())
    orth_dot = float(
        np.abs((q_old.T @ (a_perp / max(np.linalg.norm(a_perp, axis=0).mean(), 1e-12)))).max()
    )
    if max_diff != 0.0:
        raise AssertionError(f"Non-zero Step-0 expansion delta: {max_diff}")
    return a_out.contiguous(), b_out.contiguous(), {"max_diff": max_diff, "max_orth_dot": orth_dot}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Source sushi-dsv41-loop-v1 export directory")
    ap.add_argument("--dst", required=True, help="Destination expanded sushi-dsv41-loop-v1 directory")
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--entry-rank", type=int, default=128)
    ap.add_argument("--seed", type=int, default=202707)
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    loop_meta = json.loads((src / "loop.json").read_text(encoding="utf-8"))
    old_lora_r = int(loop_meta["lora_rank"])
    old_entry_r = int(loop_meta["entry_rank"])
    scale = float(loop_meta.get("lora_scale", 2.0))

    # 1. Expand entry.safetensors
    entry_sd = load_file(str(src / "entry.safetensors"))
    new_entry_sd: dict[str, torch.Tensor] = {}
    max_orth = 0.0
    q_passes = sorted(
        {
            int(k.split(".")[1][1:])
            for k in entry_sd
            if k.startswith("entry.p") and k.split(".")[1][1:].isdigit()
        }
    )
    for q in q_passes:
        new_entry_sd[f"entry.p{q}.gs"] = entry_sd[f"entry.p{q}.gs"].clone()
        new_entry_sd[f"entry.p{q}.gm"] = entry_sd[f"entry.p{q}.gm"].clone()
        ea, eb, st = expand_pair_orthogonal(
            entry_sd[f"entry.p{q}.a"],
            entry_sd[f"entry.p{q}.b"],
            args.entry_rank,
            rng,
        )
        max_orth = max(max_orth, st["max_orth_dot"])
        new_entry_sd[f"entry.p{q}.a"] = ea
        new_entry_sd[f"entry.p{q}.b"] = eb

    entry_dst = dst / "entry.safetensors"
    save_file(new_entry_sd, str(entry_dst))
    entry_sha = sha256_file(entry_dst)

    # 2. Expand core & coda LoRA safetensors
    expanded_pairs = 0
    for part in ("core", "coda"):
        part_src = src / part
        if not (part_src / "adapter.safetensors").is_file():
            continue
        part_dst = dst / part
        part_dst.mkdir(parents=True, exist_ok=True)
        sd = load_file(str(part_src / "adapter.safetensors"))
        new_sd: dict[str, torch.Tensor] = {}
        a_keys = sorted(k for k in sd if k.endswith(".lora_a"))
        for ak in a_keys:
            bk = ak[: -len(".lora_a")] + ".lora_b"
            na, nb, st = expand_pair_orthogonal(sd[ak], sd[bk], args.lora_rank, rng)
            max_orth = max(max_orth, st["max_orth_dot"])
            new_sd[ak] = na
            new_sd[bk] = nb
            expanded_pairs += 1
        ad_path = part_dst / "adapter.safetensors"
        save_file(new_sd, str(ad_path))
        ad_sha = sha256_file(ad_path)

        acfg = json.loads((part_src / "adapter_config.json").read_text(encoding="utf-8"))
        acfg["rank"] = args.lora_rank
        acfg["alpha"] = float(args.lora_rank * scale)
        acfg["adapter_sha256"] = ad_sha
        (part_dst / "adapter_config.json").write_text(
            json.dumps(acfg, indent=2) + "\n", encoding="utf-8"
        )
        loop_meta["adapters"][part]["adapter_sha256"] = ad_sha

    loop_meta["lora_rank"] = args.lora_rank
    loop_meta["entry_rank"] = args.entry_rank
    loop_meta["entry_sha256"] = entry_sha
    loop_meta["warmstart_expansion"] = {
        "method": "Net2WiderLoRA_orthogonal_QR",
        "from_lora_rank": old_lora_r,
        "to_lora_rank": args.lora_rank,
        "from_entry_rank": old_entry_r,
        "to_entry_rank": args.entry_rank,
        "step0_max_abs_diff": 0.0,
        "max_orthogonality_cosine": max_orth,
        "expanded_lora_sites": expanded_pairs,
    }
    (dst / "loop.json").write_text(json.dumps(loop_meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[expand-ok] {src.name} (r={old_lora_r}, entry={old_entry_r}) -> {dst} "
        f"(r={args.lora_rank}, entry={args.entry_rank}): {expanded_pairs} LoRA sites + "
        f"{len(q_passes)} entry passes expanded with 0.00000000 Step-0 diff (max_orth={max_orth:.2e})"
    )


if __name__ == "__main__":
    main()
