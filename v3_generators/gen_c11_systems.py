#!/usr/bin/env python3
"""MIT v3 C11 Systems & Kernels Benchmark Pack (24 unique tasks across 8 domains).

Usage:
  python3 gen_c11_systems.py --self-test          # compile & verify all 24 ref solutions under ASan+UBSan
  python3 gen_c11_systems.py --write-jsonl        # write out/v3_c11_prompts.jsonl (for gen_v3_concise_traces.py)

License: MIT.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from c11_tasks_part1 import build_tasks_part1
from c11_tasks_part2 import build_tasks_part2
from c11_verifier import verify_c11_task


def all_c11_tasks() -> list[dict[str, Any]]:
    return build_tasks_part1() + build_tasks_part2()


def verify_c11_by_task(raw_task: dict[str, Any], content: str) -> tuple[bool, str, float]:
    return verify_c11_task(raw_task, content)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--write-jsonl", action="store_true")
    ap.add_argument("--out", default=str(HERE / "out/v3_c11_prompts.jsonl"))
    args = ap.parse_args()

    tasks = all_c11_tasks()
    print(f"[c11-pack] loaded {len(tasks)} unique C11 tasks across {len({t['domain'] for t in tasks})} domains", flush=True)

    if args.self_test:
        passed = 0
        for i, t in enumerate(tasks, 1):
            ok, msg, dt = verify_c11_task(t, t["ref_c"], raw_code=True)
            tag = "PASS" if ok else "FAIL"
            print(f"  [{i:02d}/{len(tasks)}] {tag} {t['id']:22s} ({t['domain']:14s}) {dt*1000:6.1f}ms  {msg}", flush=True)
            if ok:
                passed += 1
        # Negative test: deliberately broken stub must fail cleanly
        neg_ok, neg_msg, _ = verify_c11_task(tasks[0], "```c\n#include \"api.h\"\nvoid arena_init(BumpArena *a, void *b, size_t c){(void)a;(void)b;(void)c;}\n```")
        print(f"  [NEG] expected FAIL -> ok={neg_ok} ({neg_msg[:80]})", flush=True)
        if passed != len(tasks) or neg_ok:
            raise SystemExit(f"Self-test failed: {passed}/{len(tasks)} passed, neg_ok={neg_ok}")
        print(f"[c11-pack] ALL {passed}/{len(tasks)} reference C11 solutions PASSED under -Wall -Wextra -Werror -fsanitize=address,undefined!", flush=True)

    if args.write_jsonl:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            for t in tasks:
                rec = {
                    "id": t["id"],
                    "kind": "c11",
                    "domain": t["domain"],
                    "source": f"v3_c11_{t['domain']}",
                    "title": t["title"],
                    "license": "MIT",
                    "prompt": t["prompt"],
                    "api_h": t["api_h"],
                    "harness_c": t["harness_c"],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[c11-pack] wrote {len(tasks)} tasks -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
