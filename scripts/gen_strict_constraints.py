#!/usr/bin/env python3
"""Programmatically-Verified Structured JSON & Strict Multi-Constraint Generator (100% MIT).

Trains looped passes to check multiple hard formatting, schema, and zero-fluff constraints
before emitting a single token:
  - Strict raw JSON outputs (zero markdown fences, zero preamble/postscript, exact keys,
    exact types, exact computed values verified in Python)
  - Strict multi-constraint instructions (exact bullet/sentence/word budgets, required terms,
    forbidden words/characters, deterministic Python verification)

100% MIT (original prompts + on-policy stock DeepSeek-V4.1-Flash-1017 generations).
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import argparse
import asyncio
import json
import re
import time
from pathlib import Path
from typing import Callable

import httpx

FILLER_RE = re.compile(
    r"^\s*(?:sure|certainly|absolutely|here is|here's|below is|of course|great question)",
    flags=re.IGNORECASE,
)


def _strict_json(s: str) -> tuple[bool, object]:
    """Require pure JSON with zero surrounding prose or markdown fences."""
    s = s.strip()
    if not s or s.startswith("```") or s.endswith("```"):
        return False, None
    try:
        return True, json.loads(s)
    except Exception:
        return False, None


def _words(s: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_'-]+", s)


def _sentences(s: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", s.strip()) if p.strip()]
    return parts


def _bullets(s: str) -> list[str]:
    lines = [ln.strip() for ln in s.strip().splitlines() if ln.strip()]
    if not lines or not all(ln.startswith(("- ", "* ")) for ln in lines):
        return []
    return lines


def build_tasks() -> list[tuple[str, str, bool, Callable[[str], bool]]]:
    """Return list of (id, category, use_think, verifier_fn, prompt) -> actually (id, cat, use_think, prompt, fn)."""
    raise NotImplementedError


TASKS: list[tuple[str, str, bool, str, Callable[[str], bool]]] = []


def add_task(tid: str, cat: str, use_think: bool, prompt: str, fn: Callable[[str], bool]) -> None:
    TASKS.append((tid, cat, use_think, prompt, fn))


# ==================== 16 STRICT RAW-JSON SCHEMA TASKS ====================

add_task(
    "json_001", "strict_json", False,
    "Extract the server specs from this log into raw JSON ONLY (no markdown fences, no prose) with exact keys "
    "`host` (string), `gpus` (int), `vram_gb` (int), `healthy` (bool):\n"
    "Log: Node spark2 came online with 1 GPU exposing 128 GB unified memory; healthcheck status=OK.",
    lambda s: (lambda ok, d: ok and isinstance(d, dict) and set(d.keys()) == {"host", "gpus", "vram_gb", "healthy"}
               and d["host"] == "spark2" and d["gpus"] == 1 and type(d["gpus"]) is int
               and d["vram_gb"] == 128 and type(d["vram_gb"]) is int and d["healthy"] is True)(*_strict_json(s)),
)

add_task(
    "json_002", "strict_json", True,
    "Compute the invoice totals from these line items and return ONLY raw JSON (no markdown, no explanation) "
    "with exact keys `subtotal` (number), `tax` (number), `total` (number), `item_count` (int). "
    "Items: 3x Motor @ $14.50, 2x Bracket @ $8.25, 1x Sensor @ $29.00. Tax rate: 10%.",
    lambda s: (lambda ok, d: ok and isinstance(d, dict) and set(d.keys()) == {"subtotal", "tax", "total", "item_count"}
               and abs(float(d["subtotal"]) - 89.0) < 1e-6 and abs(float(d["tax"]) - 8.9) < 1e-6
               and abs(float(d["total"]) - 97.9) < 1e-6 and d["item_count"] == 6 and type(d["item_count"]) is int)(*_strict_json(s)),
)

add_task(
    "json_003", "strict_json", False,
    "Convert this CSV into a raw JSON array of objects ONLY (no fences, no extra text). "
    "Keep `age` as integer and `active` as boolean:\n"
    "name,age,active\nAda,36,true\nAlan,41,false\nGrace,85,true",
    lambda s: (lambda ok, d: ok and isinstance(d, list) and len(d) == 3
               and d == [{"name": "Ada", "age": 36, "active": True},
                         {"name": "Alan", "age": 41, "active": False},
                         {"name": "Grace", "age": 85, "active": True}])(*_strict_json(s)),
)

add_task(
    "json_004", "strict_json", True,
    "Given jobs: A(duration=4, priority=2), B(duration=2, priority=5), C(duration=6, priority=5), D(duration=1, priority=1). "
    "Sort by priority descending, breaking ties by duration ascending. Return ONLY raw JSON with exact keys "
    "`order` (array of job name strings) and `total_duration` (int).",
    lambda s: (lambda ok, d: ok and isinstance(d, dict) and set(d.keys()) == {"order", "total_duration"}
               and d["order"] == ["B", "C", "A", "D"] and d["total_duration"] == 13 and type(d["total_duration"]) is int)(*_strict_json(s)),
)

add_task(
    "json_005", "strict_json", False,
    "Parse the semantic version `2.14.0-rc.3+build.91` into raw JSON ONLY (no markdown, no prose) "
    "with exact keys `major` (int), `minor` (int), `patch` (int), `prerelease` (string), `build` (string).",
    lambda s: (lambda ok, d: ok and isinstance(d, dict) and set(d.keys()) == {"major", "minor", "patch", "prerelease", "build"}
               and d == {"major": 2, "minor": 14, "patch": 0, "prerelease": "rc.3", "build": "build.91"})(*_strict_json(s)),
)

add_task(
    "json_006", "strict_json", True,
    "Return ONLY raw JSON (no fences, no text) representing a tool call to `search_logs` with exact schema: "
    "`{\"tool\": \"search_logs\", \"arguments\": {\"service\": string, \"level\": \"ERROR\"|\"WARN\", \"limit\": int}}`. "
    "Request: Show the last 25 error entries for the payment-worker service.",
    lambda s: (lambda ok, d: ok and isinstance(d, dict) and set(d.keys()) == {"tool", "arguments"}
               and d["tool"] == "search_logs" and isinstance(d["arguments"], dict)
               and set(d["arguments"].keys()) == {"service", "level", "limit"}
               and d["arguments"]["service"] == "payment-worker" and d["arguments"]["level"] == "ERROR"
               and d["arguments"]["limit"] == 25 and type(d["arguments"]["limit"]) is int)(*_strict_json(s)),
)

add_task(
    "json_007", "strict_json", True,
    "Analyze the numbers [12, 7, 19, 4, 19, 11]. Return ONLY raw JSON with exact keys "
    "`min` (int), `max` (int), `sum` (int), `unique_sorted` (list of ints), `has_duplicates` (bool).",
    lambda s: (lambda ok, d: ok and isinstance(d, dict)
               and set(d.keys()) == {"min", "max", "sum", "unique_sorted", "has_duplicates"}
               and d == {"min": 4, "max": 19, "sum": 72, "unique_sorted": [4, 7, 11, 12, 19], "has_duplicates": True})(*_strict_json(s)),
)

add_task(
    "json_008", "strict_json", False,
    "Normalize these tags `[\"  Python \", \"ML\", \"python\", \"cuda\", \"ML\", \"C++\"]` to lowercase, deduplicate preserving first-seen order, "
    "and return ONLY raw JSON with exact keys `tags` (array of strings) and `removed_duplicates` (int).",
    lambda s: (lambda ok, d: ok and isinstance(d, dict) and set(d.keys()) == {"tags", "removed_duplicates"}
               and d == {"tags": ["python", "ml", "cuda", "c++"], "removed_duplicates": 2})(*_strict_json(s)),
)

add_task(
    "json_009", "strict_json", True,
    "Parse this HTTP status summary into raw JSON ONLY (no prose, no fences): "
    "`200: 1450, 201: 50, 404: 38, 500: 12`. Return exact keys `ok_2xx` (int), `client_4xx` (int), `server_5xx` (int), `total` (int).",
    lambda s: (lambda ok, d: ok and isinstance(d, dict) and set(d.keys()) == {"ok_2xx", "client_4xx", "server_5xx", "total"}
               and d == {"ok_2xx": 1500, "client_4xx": 38, "server_5xx": 12, "total": 1550})(*_strict_json(s)),
)

add_task(
    "json_010", "strict_json", False,
    "Return ONLY a raw JSON object mapping the first 5 prime numbers (as string keys `\"1\"`..`\"5\"`) to their squares (as ints). "
    "No markdown fences, no commentary.",
    lambda s: (lambda ok, d: ok and isinstance(d, dict)
               and d == {"1": 4, "2": 9, "3": 25, "4": 49, "5": 121})(*_strict_json(s)),
)

add_task(
    "json_011", "strict_json", True,
    "Given a 3D box of dimensions width=80mm, depth=50mm, height=30mm with wall thickness=3mm (hollow open-top box, floor=3mm), "
    "compute outer volume, inner cavity volume, and solid plastic volume in cubic millimeters. "
    "Return ONLY raw JSON with exact integer keys `outer_mm3`, `cavity_mm3`, `solid_mm3`.",
    # outer = 80*50*30 = 120000; inner = (80-6)*(50-6)*(30-3) = 74*44*27 = 87912; solid = 32088
    lambda s: (lambda ok, d: ok and isinstance(d, dict) and set(d.keys()) == {"outer_mm3", "cavity_mm3", "solid_mm3"}
               and d == {"outer_mm3": 120000, "cavity_mm3": 87912, "solid_mm3": 32088})(*_strict_json(s)),
)

add_task(
    "json_012", "strict_json", False,
    "Classify each email as valid or invalid (must contain exactly one `@` and a dot after `@` with non-empty parts) "
    "for `[\"a@b.com\", \"bad@@x.io\", \"nodot@localhost\", \"jordi@spark.ai\"]`. "
    "Return ONLY raw JSON with exact keys `valid` (list) and `invalid` (list), preserving input order.",
    lambda s: (lambda ok, d: ok and isinstance(d, dict) and set(d.keys()) == {"valid", "invalid"}
               and d == {"valid": ["a@b.com", "jordi@spark.ai"], "invalid": ["bad@@x.io", "nodot@localhost"]})(*_strict_json(s)),
)

add_task(
    "json_013", "strict_json", True,
    "Merge defaults `{\"timeout\": 30, \"retries\": 3, \"tls\": true}` with override `{\"timeout\": 10, \"host\": \"10.0.0.5\"}` "
    "where override wins on collisions. Return ONLY raw JSON with the merged object.",
    lambda s: (lambda ok, d: ok and isinstance(d, dict)
               and d == {"timeout": 10, "retries": 3, "tls": True, "host": "10.0.0.5"})(*_strict_json(s)),
)

add_task(
    "json_014", "strict_json", True,
    "Extract dependency cycles from directed edges: A->B, B->C, C->A, C->D. "
    "Return ONLY raw JSON with exact keys `has_cycle` (bool), `cycle_nodes_sorted` (list of strings), `leaf_nodes` (list of strings).",
    lambda s: (lambda ok, d: ok and isinstance(d, dict)
               and set(d.keys()) == {"has_cycle", "cycle_nodes_sorted", "leaf_nodes"}
               and d == {"has_cycle": True, "cycle_nodes_sorted": ["A", "B", "C"], "leaf_nodes": ["D"]})(*_strict_json(s)),
)

add_task(
    "json_015", "strict_json", False,
    "Return ONLY raw JSON with exact keys `ok` (bool), `missing` (sorted list of strings) after checking required fields "
    "`[\"id\", \"email\", \"role\", \"created_at\"]` against payload `{\"id\": 42, \"role\": \"admin\"}`.",
    lambda s: (lambda ok, d: ok and isinstance(d, dict) and set(d.keys()) == {"ok", "missing"}
               and d == {"ok": False, "missing": ["created_at", "email"]})(*_strict_json(s)),
)

add_task(
    "json_016", "strict_json", True,
    "Convert 172.16.0.10 to binary octets and compute whether it is RFC 1918 private. "
    "Return ONLY raw JSON with exact keys `octets` (list of 4 ints), `binary` (list of 4 eight-bit strings), `rfc1918_private` (bool).",
    lambda s: (lambda ok, d: ok and isinstance(d, dict) and set(d.keys()) == {"octets", "binary", "rfc1918_private"}
               and d == {"octets": [172, 16, 0, 10],
                         "binary": ["10101100", "00010000", "00000000", "00001010"],
                         "rfc1918_private": True})(*_strict_json(s)),
)

# ==================== 20 STRICT MULTI-CONSTRAINT & ZERO-FLUFF TASKS ====================

add_task(
    "cons_001", "strict_constraint", False,
    "Give me the top 3 reasons a CUDA kernel underperforms on memory-bound decode. "
    "Constraints: EXACTLY 3 bullet points starting with `- `, total response under 55 words, no intro or outro line.",
    lambda s: (not FILLER_RE.search(s)) and len(_bullets(s)) == 3 and 18 <= len(_words(s)) <= 55,
)

add_task(
    "cons_002", "strict_constraint", True,
    "Explain why B-tree indexes speed up SQL range queries in EXACTLY 2 sentences. "
    "Total length must be between 25 and 45 words. Include the exact word `sorted` and do NOT use the word `basically`.",
    lambda s: (not FILLER_RE.search(s)) and len(_sentences(s)) == 2 and 25 <= len(_words(s)) <= 45
              and re.search(r"\bsorted\b", s, re.I) is not None and re.search(r"\bbasically\b", s, re.I) is None,
)

add_task(
    "cons_003", "strict_constraint", False,
    "Compare `git merge` and `git rebase` in EXACTLY 3 bullet points (`- `). "
    "Each bullet must be 15 words or fewer. Include the words `history` and `shared`. Zero intro or closing text.",
    lambda s: (lambda bs: len(bs) == 3 and all(3 <= len(_words(b)) <= 15 for b in bs)
               and re.search(r"\bhistory\b", s, re.I) is not None and re.search(r"\bshared\b", s, re.I) is not None)(_bullets(s)),
)

add_task(
    "cons_004", "strict_constraint", True,
    "Write a 4-line checklist for checking a 3D-printable STL before slicing. "
    "Constraints: EXACTLY 4 numbered lines (`1. ` through `4. `), no title, no closing line, under 50 words total, "
    "must include `manifold` and `overhang`.",
    lambda s: (lambda lns: len(lns) == 4 and all(lns[i].startswith(f"{i+1}. ") for i in range(4))
               and 20 <= len(_words(s)) <= 50 and "manifold" in s.lower() and "overhang" in s.lower())(
        [ln.strip() for ln in s.strip().splitlines() if ln.strip()]
    ),
)

add_task(
    "cons_005", "strict_constraint", True,
    "Explain what KV cache quantization trades off in EXACTLY 3 sentences, 35 to 65 words total, "
    "including `memory` and `precision`, and WITHOUT using the words `however`, `moreover`, or `delve`.",
    lambda s: (not FILLER_RE.search(s)) and len(_sentences(s)) == 3 and 35 <= len(_words(s)) <= 65
              and "memory" in s.lower() and "precision" in s.lower()
              and not re.search(r"\b(?:however|moreover|delve)\b", s, re.I),
)

add_task(
    "cons_006", "strict_constraint", False,
    "Should I use `pickle` to deserialize untrusted user uploads in a web API? "
    "Constraints: First word must be `No.` Total response EXACTLY 2 sentences, under 40 words, mention `code execution` and `JSON`.",
    lambda s: s.strip().startswith("No.") and len(_sentences(s)) == 2 and len(_words(s)) <= 40
              and "code execution" in s.lower() and "json" in s.lower(),
)

add_task(
    "cons_007", "strict_constraint", False,
    "Output a valid 4-row Markdown table (header + separator + 3 data rows) comparing `PLA`, `PETG`, and `ABS` "
    "with exact columns `Material | Temp | Strength`. Output ONLY the table, zero prose before or after.",
    lambda s: (lambda lns: len(lns) == 5 and all(ln.startswith("|") and ln.endswith("|") for ln in lns)
               and "material" in lns[0].lower() and "pla" in s.lower() and "petg" in s.lower() and "abs" in s.lower())(
        [ln.strip() for ln in s.strip().splitlines() if ln.strip()]
    ),
)

add_task(
    "cons_008", "strict_constraint", True,
    "Write a single valid Python expression (NO `def`, NO imports, NO markdown fences, NO explanation) "
    "that maps a list `nums` to the sum of squares of its even elements.",
    lambda s: (lambda code: "\n" not in code and "def " not in code and "import" not in code and "```" not in code
               and eval(code, {"__builtins__": {"sum": sum}}, {"nums": [1, 2, 3, 4, 5, 6]}) == 56
               and eval(code, {"__builtins__": {"sum": sum}}, {"nums": [1, 3, 5]}) == 0)(s.strip()),
)

add_task(
    "cons_009", "strict_constraint", True,
    "Describe TCP congestion control in EXACTLY 1 sentence of 18 to 30 words without using the letter `z` or any bullet points.",
    lambda s: (not FILLER_RE.search(s)) and len(_sentences(s)) == 1 and 18 <= len(_words(s)) <= 30
              and "z" not in s.lower() and "\n" not in s.strip(),
)

add_task(
    "cons_010", "strict_constraint", False,
    "Give 4 concrete ways to reduce Docker image size. "
    "Constraints: EXACTLY 4 bullet points (`- `), max 10 words per bullet, no preamble or footer.",
    lambda s: (lambda bs: len(bs) == 4 and all(3 <= len(_words(b)) <= 10 for b in bs))(_bullets(s)),
)

add_task(
    "cons_011", "strict_constraint", True,
    "Answer this bluntly: Does adding `async` in front of a CPU-bound Python loop make it run faster on multiple cores? "
    "Constraints: Start with `No` (first word), 20 to 45 words total, mention `GIL` and `event loop`, zero markdown headings.",
    lambda s: re.match(r"^No\b", s.strip()) is not None and 20 <= len(_words(s)) <= 45
              and "gil" in s.lower() and "event loop" in s.lower() and "#" not in s,
)

add_task(
    "cons_012", "strict_constraint", True,
    "Output ONLY a single raw regex string (no delimiters, no backticks, no prose) matching exact ISO dates `YYYY-MM-DD` "
    "where year is 4 digits, month is `01`-`12`, and day is `01`-`31`.",
    lambda s: (lambda rx: "\n" not in rx and "`" not in rx and " " not in rx
               and bool(re.fullmatch(rx, "2026-12-02")) and bool(re.fullmatch(rx, "1999-01-31"))
               and not bool(re.fullmatch(rx, "2026-13-01")) and not bool(re.fullmatch(rx, "2026-00-10"))
               and not bool(re.fullmatch(rx, "2026-05-32")) and not bool(re.fullmatch(rx, "26-05-10")))(s.strip()),
)

add_task(
    "cons_013", "strict_constraint", False,
    "Explain why SSD random 4K IOPS matters more than sequential read speed for booting an OS. "
    "Constraints: EXACTLY 2 sentences, 25 to 50 words, include `small` and `latency`, no filler opener.",
    lambda s: (not FILLER_RE.search(s)) and len(_sentences(s)) == 2 and 25 <= len(_words(s)) <= 50
              and "small" in s.lower() and "latency" in s.lower(),
)

add_task(
    "cons_014", "strict_constraint", True,
    "List EXACTLY 5 Unix command-line tools for diagnosing a slow Linux server, one per line in the format `tool: 4-to-7-word purpose`. "
    "No numbering, no bullets, no intro or outro.",
    lambda s: (lambda lns: len(lns) == 5 and all(":" in ln and not ln.startswith(("-", "*", "1"))
               and 4 <= len(_words(ln.split(":", 1)[1])) <= 7 for ln in lns))(
        [ln.strip() for ln in s.strip().splitlines() if ln.strip()]
    ),
)

add_task(
    "cons_015", "strict_constraint", False,
    "Give the exact bottom-line rule for choosing `VARCHAR` vs `TEXT` in PostgreSQL. "
    "Constraints: 15 to 40 words total, no headings, no bullets, include `performance`.",
    lambda s: (not FILLER_RE.search(s)) and 15 <= len(_words(s)) <= 40
              and "#" not in s and not _bullets(s) and "performance" in s.lower(),
)

add_task(
    "cons_016", "strict_constraint", True,
    "Write a single-line bash command (no markdown fences, no commentary) using `find` to list all `.log` files "
    "larger than 50 megabytes inside `/var/log`.",
    lambda s: (lambda c: "\n" not in c and "```" not in c and c.startswith("find ")
               and "/var/log" in c and "*.log" in c and "+50M" in c)(s.strip()),
)

add_task(
    "cons_017", "strict_constraint", True,
    "Explain what makes a hash function cryptographically secure vs a plain checksum like CRC32. "
    "Constraints: EXACTLY 3 bullet points (`- `), total words between 30 and 65, must include `collision` and `preimage`, zero prose outside the bullets.",
    lambda s: len(_bullets(s)) == 3 and 30 <= len(_words(s)) <= 65
              and "collision" in s.lower() and "preimage" in s.lower(),
)

add_task(
    "cons_018", "strict_constraint", False,
    "Summarize the difference between symmetric and asymmetric encryption in EXACTLY 2 sentences. "
    "First sentence must mention `same key`, second sentence must mention `public` and `private`. Under 45 words total.",
    lambda s: (lambda ss: len(ss) == 2 and "same key" in ss[0].lower()
               and "public" in ss[1].lower() and "private" in ss[1].lower()
               and len(_words(s)) <= 45)(_sentences(s)),
)

add_task(
    "cons_019", "strict_constraint", True,
    "You are asked: 'Should we rewrite our working 50k-LOC backend in Rust this quarter just for fun?' "
    "Give a direct engineering verdict in 25 to 55 words, no bullets, no headings, start with `No`, include `risk` and `bottleneck`.",
    lambda s: re.match(r"^No\b", s.strip()) is not None and 25 <= len(_words(s)) <= 55
              and "#" not in s and not _bullets(s) and "risk" in s.lower() and "bottleneck" in s.lower(),
)

add_task(
    "cons_020", "strict_constraint", True,
    "Return ONLY valid CSV with exact header `metric,unit,direction` and EXACTLY 3 data rows for `latency`, `throughput`, and `vram_usage` "
    "(where direction is `lower_is_better` or `higher_is_better`). No markdown fences, no extra lines.",
    lambda s: (lambda lns: len(lns) == 4 and lns[0] == "metric,unit,direction"
               and {ln.split(",")[0] for ln in lns[1:]} == {"latency", "throughput", "vram_usage"}
               and all(len(ln.split(",")) == 3 and ln.split(",")[2] in ("lower_is_better", "higher_is_better") for ln in lns[1:]))(
        [ln.strip() for ln in s.strip().splitlines() if ln.strip()]
    ),
)


async def run_all(args) -> None:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(args.concurrency)
    kept: list[dict] = []
    t0 = time.perf_counter()

    limits = httpx.Limits(max_connections=args.concurrency + 4, max_keepalive_connections=args.concurrency + 4)
    async with httpx.AsyncClient(base_url=args.base_url, timeout=httpx.Timeout(180.0), limits=limits) as client:
        async def gen_one(tid: str, cat: str, use_think: bool, prompt: str, verify_fn: Callable[[str], bool]) -> None:
            temps = [0.2, 0.45, 0.7, 0.9][: args.k]

            async def sample(tp: float) -> dict:
                async with sem:
                    body = {
                        "model": args.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 1200 if use_think else 512,
                        "temperature": tp,
                        "top_p": 0.95,
                        "chat_template_kwargs": (
                            {"enable_thinking": True, "reasoning_effort": "low"}
                            if use_think
                            else {"enable_thinking": False}
                        ),
                    }
                    try:
                        resp = await client.post("/v1/chat/completions", json=body)
                        resp.raise_for_status()
                        d = resp.json()
                    except Exception:
                        return {"ok": False}
                    ch = d["choices"][0]
                    if ch.get("finish_reason") != "stop":
                        return {"ok": False}
                    msg = ch["message"]
                    content = (msg.get("content") or "").strip()
                    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
                    try:
                        ok = bool(verify_fn(content))
                    except Exception:
                        ok = False
                    return {"ok": ok, "content": content, "reasoning": reasoning, "len": len(content) + len(reasoning)}

            cands = await asyncio.gather(*(sample(tp) for tp in temps))
            good = [c for c in cands if c["ok"]]
            if not good:
                return
            # Prefer cleanest, tightest verified candidate
            best = min(good, key=lambda c: c["len"])
            asst: dict = {"role": "assistant", "content": best["content"]}
            if use_think and best["reasoning"]:
                asst["reasoning_content"] = best["reasoning"]
            kept.append({
                "id": tid,
                "source": f"spark_ds41f_{cat}",
                "license": "MIT",
                "category": cat,
                "verified_by": "python_programmatic_checker",
                "effort": 50 if (use_think and best["reasoning"]) else None,
                "messages": [{"role": "user", "content": prompt}, asst],
            })

        await asyncio.gather(*(gen_one(*t) for t in TASKS))

    kept.sort(key=lambda r: r["id"])
    with out_path.open("w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[strict] DONE: {len(kept)}/{len(TASKS)} verified rows -> {out_path} ({time.perf_counter() - t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=_os.environ.get("RING1_BASE_URL", "http://127.0.0.1:18091"))
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--out", default=str(_REPO_ROOT / "strict_traces/strict_constraints.jsonl"))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=6)
    args = ap.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
