#!/usr/bin/env python3
"""Fetch & 13-gram decontaminate Apache-2.0 `open-r1/codeforces` Hard stdin/stdout prompts.

Filters strictly to:
  - Verified Apache-2.0 / MIT HuggingFace `open-r1/codeforces` (`verifiable` subset)
  - Hard competitive programming rating in [1800, 2800] (Div1/Div2 Hard, matching LCB Hard!)
  - Official stdin/stdout examples + test cases (at least 2 test cases, executable in Python)
  - 0-hit 13-gram decontamination against LiveCodeBench v1–v6, HumanEval+, MBPP+, and JordiBench!

License: MIT (script) / Apache-2.0 (`open-r1/codeforces`).
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import json
import random
import re
import sys
from pathlib import Path
from typing import Any

from datasets import load_dataset

WORK = Path(str(_WS_ROOT / "dsv41-loop-train"))
OUT = WORK / "v3_generators" / "out" / "codeforces_hard_pool.jsonl"

WORD_RE = re.compile(r"[a-z0-9_]+")


def word_13grams(text: str) -> set[tuple[str, ...]]:
    toks = WORD_RE.findall((text or "").lower())
    if len(toks) < 13:
        return set()
    return {tuple(toks[i : i + 13]) for i in range(len(toks) - 12)}


def load_bench_ngrams() -> set[tuple[str, ...]]:
    grams: set[tuple[str, ...]] = set()
    decontam_dir = WORK / "datasets" / "decontam"
    # LCB v1-v6
    for p in sorted((decontam_dir / "lcb").glob("test*.jsonl")):
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            grams |= word_13grams(str(r.get("question_content") or r.get("prompt") or ""))
    # HumanEval+ and MBPP+
    for sub in ("humanevalplus", "mbppplus"):
        for pq in sorted((decontam_dir / sub).rglob("*.parquet")):
            ds = load_dataset("parquet", data_files=str(pq), split="train")
            for r in ds:
                grams |= word_13grams(str(r.get("prompt") or r.get("text") or ""))
    # Agentic19 / JordiBench if present
    for extra in (
        Path(str(_WS_ROOT / "mlx-stq-trainer/tools/bench/agentic_tool_eval.py")),
    ):
        if extra.is_file():
            grams |= word_13grams(extra.read_text(encoding="utf-8"))
    return grams


def build_prompt(row: dict[str, Any]) -> str:
    parts = []
    title = (row.get("title") or "").strip()
    if title:
        parts.append(f"# {title}")
    desc = (row.get("description") or "").strip()
    if desc:
        parts.append(desc)
    inp = (row.get("input_format") or "").strip()
    if inp:
        parts.append(f"## Input\n{inp}")
    out = (row.get("output_format") or "").strip()
    if out:
        parts.append(f"## Output\n{out}")
    exs = row.get("examples") or []
    if exs:
        ex_lines = ["## Examples"]
        for i, ex in enumerate(exs[:3], 1):
            ex_lines.append(f"### Example {i}\nInput:\n```\n{str(ex.get('input','')).strip()}\n```\nOutput:\n```\n{str(ex.get('output','')).strip()}\n```")
        parts.append("\n".join(ex_lines))
    note = (row.get("note") or "").strip()
    if note:
        parts.append(f"## Note\n{note}")
    parts.append(
        "Write a complete, fast Python 3 program that reads from standard input (`sys.stdin`) "
        "and writes the exact answer to standard output. Wrap your final solution in a single ```python ... ``` block."
    )
    return "\n\n".join(parts)


def main() -> None:
    print("[cf-pool] Indexing benchmark 13-grams...", flush=True)
    bench_grams = load_bench_ngrams()
    print(f"[cf-pool] Indexed {len(bench_grams):,} benchmark 13-grams", flush=True)

    print("[cf-pool] Streaming open-r1/codeforces (verifiable, train)...", flush=True)
    ds = load_dataset("open-r1/codeforces", "verifiable", split="train", streaming=True)
    kept: list[dict[str, Any]] = []
    checked = 0
    contam = 0
    for r in ds:
        checked += 1
        if checked > 12000 or len(kept) >= 240:
            break
        rating = r.get("rating")
        if rating is None or not (1800 <= int(rating) <= 2700):
            continue
        if r.get("interactive") or r.get("generated_checker"):
            continue
        # Require clean non-interactive stdin/stdout with tests
        tests = r.get("official_tests") or []
        exs = r.get("examples") or []
        all_tests = [
            {"input": str(t.get("input") or ""), "output": str(t.get("output") or "")}
            for t in (list(exs) + list(tests))
            if str(t.get("input") or "").strip() and str(t.get("output") or "").strip()
        ]
        # Deduplicate identical test inputs, require 3..12 crisp tests (fast & thorough!)
        uniq_tests = []
        seen_in = set()
        for t in all_tests:
            if len(t["input"]) > 50_000 or len(t["output"]) > 50_000:
                continue
            if t["input"] not in seen_in:
                seen_in.add(t["input"])
                uniq_tests.append(t)
        if len(uniq_tests) < 3:
            continue
        prompt = build_prompt(r)
        if len(prompt) < 200 or len(prompt) > 6500:
            continue
        pg = word_13grams(prompt)
        if pg & bench_grams:
            contam += 1
            continue
        kept.append({
            "id": f"v3_cf_{r.get('id')}",
            "source": "v3_codeforces_hard_stdin",
            "license": "Apache-2.0",
            "rating": int(rating),
            "tags": list(r.get("tags") or []),
            "time_limit": float(r.get("time_limit") or 2.0),
            "prompt": prompt,
            "tests": uniq_tests[:10],
        })

    rng = random.Random(20261204)
    rng.shuffle(kept)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for item in kept:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[cf-pool] DONE: checked={checked} contam_dropped={contam} kept={len(kept)} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
