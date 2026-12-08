#!/usr/bin/env python3
"""Pure-CPU Shorter-Core `sushi-dsv41-loop-v1` Warm-Start Projector for `AutoLoop-V1` (`AC-8` Speed+IQ Ratchet).

Slices a trained `12L` (`L24–35`) `sushi-dsv41-loop-v1` export (`r=64, entry=128`) down to a shorter core span
(e.g. `--core-start 28` for `8L: L28–35`, `-31%` Pass-2 latency; or `--core-start 30` for `6L: L30–35`, `-48%` Pass-2 latency),
preserving `entry.safetensors`, `coda/adapter.safetensors` + `coda/adapter_config.json` (`L36–37`), and all surviving
core layer LoRA tensors (`blocks.{L}.*` for `L in core_start..35`) + updated `core/adapter_config.json` bit-identically
so `loop_sft_train.py --core {core_start}-35` (or zero-shot vLLM Ring-2 boot!) runs cleanly out of the box.

License: MIT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from safetensors.numpy import load_file, save_file


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Source sushi-dsv41-loop-v1 export dir (e.g. exports/adapter-candidate-7.1)")
    ap.add_argument("--out", required=True, help="Destination warmstart export dir")
    ap.add_argument("--core-start", type=int, required=True, choices=(26, 28, 30, 32))
    ap.add_argument("--core-end", type=int, default=36, help="Exclusive core end layer (default 36 -> inclusive 35)")
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "core").mkdir(parents=True, exist_ok=True)
    (out / "coda").mkdir(parents=True, exist_ok=True)

    meta = json.loads((src / "loop.json").read_text(encoding="utf-8"))
    shutil.copy2(src / "entry.safetensors", out / "entry.safetensors")
    shutil.copy2(src / "coda" / "adapter.safetensors", out / "coda" / "adapter.safetensors")
    if (src / "coda" / "adapter_config.json").is_file():
        shutil.copy2(src / "coda" / "adapter_config.json", out / "coda" / "adapter_config.json")
    if (src / "mtp_main_proj_folded_fp8_t2.safetensors").is_file():
        shutil.copy2(src / "mtp_main_proj_folded_fp8_t2.safetensors", out / "mtp_main_proj_folded_fp8_t2.safetensors")

    keep_layers = list(range(args.core_start, args.core_end))
    keep_prefixes = tuple(
        pfx
        for l in keep_layers
        for pfx in (f"blocks.{l}.", f"layers.{l}.", f"model.layers.{l}.")
    )
    src_core = load_file(str(src / "core" / "adapter.safetensors"))
    sliced_core = {k: v for k, v in src_core.items() if k.startswith(keep_prefixes)}
    if not sliced_core:
        raise RuntimeError(f"No matching core keys for layers {keep_layers}; sample keys={list(src_core.keys())[:5]}")

    core_out_file = out / "core" / "adapter.safetensors"
    save_file(sliced_core, str(core_out_file))
    core_sha = sha256_file(core_out_file)

    if (src / "core" / "adapter_config.json").is_file():
        core_cfg = json.loads((src / "core" / "adapter_config.json").read_text(encoding="utf-8"))
        core_cfg["adapter_layers"] = keep_layers
        core_cfg["adapter_sha256"] = core_sha
        (out / "core" / "adapter_config.json").write_text(json.dumps(core_cfg, indent=2) + "\n", encoding="utf-8")

    meta["core"] = [args.core_start, args.core_end]
    meta["entry_sha256"] = sha256_file(out / "entry.safetensors")
    meta["adapters"]["core"]["layers"] = keep_layers
    meta["adapters"]["core"]["adapter_sha256"] = core_sha
    meta["adapters"]["coda"]["adapter_sha256"] = sha256_file(out / "coda" / "adapter.safetensors")
    meta["shorter_core_projection"] = {
        "from_export": src.name,
        "core_span": [args.core_start, args.core_end],
        "kept_tensors": len(sliced_core),
        "orig_tensors": len(src_core),
    }
    (out / "loop.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[shorter-core] Projected {src.name} -> {out} (core L{args.core_start}..{args.core_end - 1}, "
        f"kept {len(sliced_core)}/{len(src_core)} core tensors)",
        flush=True,
    )


if __name__ == "__main__":
    main()
