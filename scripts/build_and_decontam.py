#!/usr/bin/env python3
"""Combine all license-clean verified trace buckets, build rows.jsonl/rows.npz, and run 13-gram decontamination."""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import json
import shutil
import subprocess
import sys
from pathlib import Path

TRAINER = Path(str(_WS_ROOT / "mlx-stq-trainer"))
PY = str(TRAINER / ".venv/bin/python")
WORK = Path(str(_WS_ROOT / "dsv41-loop-train"))
OUT = WORK / "loopdata_v1"
REPO = Path(str(_WS_ROOT / "spark-ds41f-loop-data"))


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists; remove or choose a fresh output directory")

    sources: list[str] = []
    candidates = [
        ("luvette", WORK / "datasets/luvette/data/sft-all.jsonl"),
        ("traces", WORK / "ring1_traces/ring1_sup_verified.jsonl"),
        ("traces", WORK / "ring2_traces/ring2_bestofn_verified.jsonl"),
        ("agent", WORK / "ring2_traces/ring2_agent_verified.jsonl"),
        ("traces", WORK / "literary_traces/literary_craft.jsonl"),
        ("traces", WORK / "comms_traces/direct_comms.jsonl"),
        ("traces", WORK / "strict_traces/strict_constraints.jsonl"),
        ("traces", WORK / "cad_traces/cad_build123d_verified.jsonl"),
        ("ret", WORK / "ring1_traces/ring1_ret.jsonl"),
    ]
    for kind, path in candidates:
        if path.is_file() and path.stat().st_size > 0:
            sources.extend(["--source", f"{kind}:{path}"])
        else:
            print(f"[warn] skipping missing/empty {kind}:{path}", flush=True)

    run([
        PY,
        str(TRAINER / "tools/loop_data_build.py"),
        "--tokenizer", str(WORK / "model"),
        "--out", str(OUT),
        *sources,
        "--max-tokens", "3072",
        "--think-frac", "1.0",
        "--seed", "42",
    ])

    decontam_cmd = [
        PY,
        str(TRAINER / "tools/loop_decontam.py"),
        "--tokenizer", str(WORK / "model"),
        "--rows", str(OUT / "rows.jsonl"),
        "--keys", str(OUT / "keys.txt"),
        "--out-rows", str(OUT / "rows.clean.jsonl"),
        "--out-keys", str(OUT / "keys.clean.txt"),
    ]
    for p in sorted((WORK / "datasets/decontam/lcb").glob("*.jsonl")):
        decontam_cmd.extend(["--lcb", str(p)])
    for p in sorted((WORK / "datasets/decontam/humanevalplus").rglob("*.parquet")):
        decontam_cmd.extend(["--humaneval", str(p)])
    for p in sorted((WORK / "datasets/decontam/mbppplus").rglob("*.parquet")):
        decontam_cmd.extend(["--mbpp", str(p)])
    run(decontam_cmd)

    # Copy verified receipts into public community repo
    rec_dir = REPO / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    for src, dst in (
        (OUT / "manifest.json", rec_dir / "manifest.json"),
        (OUT / "rows.clean.decontam.json", rec_dir / "rows.clean.decontam.json"),
        (WORK / "ring1_traces/ring1_gen_stats.json", rec_dir / "ring1_gen_stats.json"),
        (WORK / "ring2_traces/ring2_gen_stats.json", rec_dir / "ring2_gen_stats.json"),
    ):
        if src.is_file():
            shutil.copy2(src, dst)

    manifest = json.loads((OUT / "manifest.json").read_text())
    decontam = json.loads((OUT / "rows.clean.decontam.json").read_text())
    print("\n=== BUILD & DECONTAM SUMMARY ===", flush=True)
    print(json.dumps({
        "manifest": manifest,
        "decontam_kept": decontam["n_kept"],
        "decontam_dropped": decontam["n_dropped"],
        "decontam_pass": decontam["pass"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
