#!/usr/bin/env python3
"""MIT v3 Multi-Language Systems Pack (C++20 + Rust + TypeScript).

Usage:
  python3 gen_multilang_pack.py --self-test --write-jsonl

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

from multilang_verifier import verify_multilang_task
from pack_cpp20 import build_cpp20_tasks
from pack_rust import build_rust_tasks
from pack_ts import build_ts_tasks


def all_multilang_tasks() -> list[dict[str, Any]]:
    return build_cpp20_tasks() + build_rust_tasks() + build_ts_tasks()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--write-jsonl", action="store_true")
    ap.add_argument("--out", default=str(HERE / "out/v3_multilang_prompts.jsonl"))
    args = ap.parse_args()

    tasks = all_multilang_tasks()
    by_kind: dict[str, int] = {}
    for t in tasks:
        by_kind[t["kind"]] = by_kind.get(t["kind"], 0) + 1
    print(f"[multilang-pack] loaded {len(tasks)} unique tasks: {by_kind}", flush=True)

    if args.self_test:
        passed = 0
        for i, t in enumerate(tasks, 1):
            ok, msg, dt = verify_multilang_task(t, t["ref_code"], raw_code=True)
            tag = "PASS" if ok else "FAIL"
            print(f"  [{i:02d}/{len(tasks)}] {tag} {t['id']:26s} ({t['kind']:5s}/{t['domain']:14s}) {dt*1000:6.1f}ms  {msg}", flush=True)
            if ok:
                passed += 1
        # Negative tests: 1 broken candidate per language
        for lang_kind, bad_code in [
            ("cpp20", "```cpp\nint x = 1;\n```"),
            ("rust", "```rust\npub fn broken() {}\n```"),
            ("ts", "```ts\nexport const x = 1;\n```"),
        ]:
            sample = next(t for t in tasks if t["kind"] == lang_kind)
            nok, nmsg, _ = verify_multilang_task(sample, bad_code)
            print(f"  [NEG/{lang_kind}] expected FAIL -> ok={nok} ({nmsg[:75]})", flush=True)
            if nok:
                raise SystemExit(f"Negative test unexpectedly passed for {lang_kind}")
        if passed != len(tasks):
            raise SystemExit(f"Self-test failed: {passed}/{len(tasks)} passed")
        print(f"[multilang-pack] ALL {passed}/{len(tasks)} reference implementations PASSED strict execution verification!", flush=True)

    if args.write_jsonl:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            for t in tasks:
                rec = {
                    "id": t["id"],
                    "kind": t["kind"],
                    "domain": t["domain"],
                    "source": f"v3_{t['kind']}_{t['domain']}",
                    "title": t["title"],
                    "license": "MIT",
                    "prompt": t["prompt"],
                    "harness_code": t["harness_code"],
                    "forbid_unsafe": t.get("forbid_unsafe", True),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[multilang-pack] wrote {len(tasks)} tasks -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
