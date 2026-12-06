#!/usr/bin/env python3
"""Unified CLI & Self-Test Runner for the 100% MIT v3 Procedural Generator Suite.

Usage:
  # Run full deterministic verification suite (verifies gold PASS and buggy FAIL on every family):
  python3 generate_v3_prompts.py --test

  # Generate ready-to-use v3 prompt packs + ready-to-train zero-CoT silent multi-hop rows:
  python3 generate_v3_prompts.py --generate

License: MIT.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gen_finance_trading as fin
import gen_gamedev as gd
import gen_silent_multihop as smh


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_tests() -> None:
    print("=== Running v3 MIT Generator Deterministic Self-Tests ===", flush=True)
    smh.self_test()
    fin.self_test()
    gd.self_test()
    print("=== ALL v3 SELF-TESTS PASSED ===", flush=True)


def run_generate(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pure-CPU Silent Multi-Hop (ready-to-train direct rows, zero GPU needed!)
    smh_tasks = smh.generate_batch(count=args.n_silent, seed=args.seed)
    smh_rows = [smh.to_direct_training_row(t) for t in smh_tasks]
    write_jsonl(out_dir / "rows_silent_multihop.jsonl", smh_rows)

    # 2. Quantitative Finance & Trading prompts + embedded deterministic harnesses
    fin_tasks = fin.generate_batch(count=args.n_finance, seed=args.seed + 1)
    # Strip gold/buggy reference code from prompt pack (keep harness + meta for factory verification)
    fin_pack = [{k: v for k, v in t.items() if k not in ("gold_code", "buggy_code")} for t in fin_tasks]
    write_jsonl(out_dir / "v3_finance_prompts.jsonl", fin_pack)

    # 3. Game Dev core + Long-Context 9-file Mini-Repo Audits
    gd_core, gd_long = gd.generate_batch(count_core=args.n_gamedev, count_longctx=args.n_longctx, seed=args.seed + 2)
    gd_core_pack = [{k: v for k, v in t.items() if k not in ("gold_code", "buggy_code")} for t in gd_core]
    gd_long_pack = [{k: v for k, v in t.items() if k not in ("gold_response", "buggy_response")} for t in gd_long]
    write_jsonl(out_dir / "v3_gamedev_prompts.jsonl", gd_core_pack)
    write_jsonl(out_dir / "v3_longctx_gamedev_prompts.jsonl", gd_long_pack)

    # 4. Combined prompt pack for one-shot tomorrow trace generation
    combined = fin_pack + gd_core_pack + gd_long_pack
    write_jsonl(out_dir / "v3_all_code_prompts.jsonl", combined)

    print(f"[generate_v3_prompts] Wrote 100% MIT packs to {out_dir}:")
    print(f"  - rows_silent_multihop.jsonl      : {len(smh_rows):4d} ready-to-train zero-CoT direct rows (pure CPU)")
    print(f"  - v3_finance_prompts.jsonl        : {len(fin_pack):4d} prompts (LOB, Backtest Audit, Derivatives/Greeks)")
    print(f"  - v3_gamedev_prompts.jsonl        : {len(gd_core_pack):4d} prompts (GameLoop Audit, Ray-AABB/A*, Spatial Perf >=5x)")
    print(f"  - v3_longctx_gamedev_prompts.jsonl: {len(gd_long_pack):4d} prompts (9-file ~10K-tok multi-file repo audits)")
    print(f"  - v3_all_code_prompts.jsonl       : {len(combined):4d} total verified-execution prompts")


def main() -> None:
    ap = argparse.ArgumentParser(description="v3 MIT Procedural Generator Suite")
    ap.add_argument("--test", action="store_true", help="Run full deterministic self-test suite")
    ap.add_argument("--generate", action="store_true", help="Emit prompt packs & pure-CPU direct rows")
    ap.add_argument("--out-dir", default=str(HERE / "out"), help="Output directory")
    ap.add_argument("--n-silent", type=int, default=240)
    ap.add_argument("--n-finance", type=int, default=90)
    ap.add_argument("--n-gamedev", type=int, default=90)
    ap.add_argument("--n-longctx", type=int, default=36)
    ap.add_argument("--seed", type=int, default=20260310)
    args = ap.parse_args()
    if not args.test and not args.generate:
        args.test = True
        args.generate = True
    if args.test:
        run_tests()
    if args.generate:
        run_generate(args)


if __name__ == "__main__":
    main()
