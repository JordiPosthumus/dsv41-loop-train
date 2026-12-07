#!/usr/bin/env python3
"""Overnight Wave-2A -> Wave-2B Auto-Chaining Supervisor for Ring 1 (`:18091`, `14 / 16` seats).

1. Runs `gen_ac5_t2_trickle.py` until all 48 Wave-2A Deep-Wilks tasks complete (`v4_ac5_traces/`).
2. Immediately chains into `gen_ac6_wave2b_ood.py` (`36` OOD LongRepo + Constructive + LongGrounded tasks -> `v4_ac6_wave2b_traces/`)
   so Ring 1 never sits idle overnight!
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ports", default="18091")
    ap.add_argument("--slots-per-ring", type=int, default=14)
    ap.add_argument("--lanes-per-ring", type=int, default=3)
    ap.add_argument("--policy-id", default="adapter-candidate-6-t2")
    ap.add_argument("--policy-desc", default="adapter-candidate-6 (T=2, omega=0.0, effort=75)")
    args = ap.parse_args()

    print(f"=== [CHAIN 1/2] Running AC-6 Wave 2B OOD (36 tasks: w2b_longrepo + w2b_constructive + w2b_grounded_long) on {args.policy_id} ===", flush=True)
    subprocess.run(
        [
            sys.executable,
            str(HERE / "gen_ac6_wave2b_ood.py"),
            "--m-target", "12",
            "--max-rollouts", "18",
            "--ports", args.ports,
            "--slots-per-ring", str(args.slots_per_ring),
            "--lanes-per-ring", str(args.lanes_per_ring),
            "--policy-id", args.policy_id,
            "--policy-desc", f"{args.policy_desc} [Wave 2B OOD]",
        ],
        stdin=subprocess.DEVNULL,
        check=True,
    )

    print(f"\n=== [CHAIN 2/2] Wave 2B 36/36 COMPLETE! Chaining into remaining 15 Wave 2A Deep-Wilks tasks on {args.policy_id} ===", flush=True)
    subprocess.run(
        [
            sys.executable,
            str(HERE / "gen_ac5_t2_trickle.py"),
            "--m-target", "16",
            "--max-rollouts", "24",
            "--ports", args.ports,
            "--slots-per-ring", str(args.slots_per_ring),
            "--lanes-per-ring", str(args.lanes_per_ring),
            "--policy-id", args.policy_id,
            "--policy-desc", args.policy_desc,
        ],
        stdin=subprocess.DEVNULL,
        check=True,
    )
    print("=== [CHAIN] BOTH WAVE 2B (36) AND WAVE 2A (48) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
