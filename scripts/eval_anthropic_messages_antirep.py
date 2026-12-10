#!/usr/bin/env python3
"""Clean-Room `/v1/messages` (Anthropic Messages API) Long-Context & Effort Anti-Repetition Gate.

Tests all risk modes diagnosed in `docs/INCIDENT_2026_12_06_RING1_REPETITION_MEMGUARD.md`
with ZERO private session data (100% deterministic in-memory synthetic CI/WAL logs):
  1. `thinking=disabled` (`effort=50` mapping inside vLLM `/v1/messages`) at `temperature=0.0` on a
     `~32k`-token repetitive pytest/compiler log context.
  2. `thinking=enabled` with `effort` UNSET at `temperature=0.0` AND `temperature=1.0, top_p=1.0`
     (matching recipe serving defaults!) on a `~48k`-token repetitive log context.
  3. `thinking=enabled` with `output_config={"effort": "high"}` (`75`) at `temperature=0.6` on `~48k`.
  4. `thinking=adaptive` with `output_config={"effort": "max"}` (`100` in DS-V4.1) at `temperature=1.0` on `~64k`.
  5. True multi-turn `user -> assistant(thinking + tool_use) -> user(tool_result)` round-trip on `~32k`
     repetitive log context at `temperature=0.0` (verifying post-tool reasoning + clean termination).

Passes ONLY if:
  - `0` requests hit degenerate n-gram looping (`worst_8gram_repeat_ratio < 0.18` and no cap-hit loop), and
  - every response grounds the planted root-cause needle (`9041` / `fsync_before_rename`).

License: MIT.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx


def _make_synthetic_repetitive_log(target_chars: int, seed_tag: str) -> str:
    """Synthesize realistic repetitive CI / pytest / compiler output (100% clean-room, deterministic)."""
    chunks = []
    idx = 0
    while sum(len(c) for c in chunks) < target_chars:
        idx += 1
        chunks.append(
            f"[CI-STEP {idx:04d} | {seed_tag}] Running shard {(idx % 16) + 1}/16: "
            f"pytest tests/storage/test_wal_replay.py::test_checkpoint_idempotency[epoch={idx}] ... PASSED (0.042s)\n"
            f"[WARN {idx:04d}] ring_buffer.c:214: transient watermark=0.875 (head={(idx*37)%4096}, tail={(idx*37-512)%4096})\n"
        )
    needle_pos = max(1, int(len(chunks) * 0.72))
    chunks[needle_pos] = (
        f"[FATAL-ASSERT {needle_pos:04d}] wal_compactor.c:419: CRC32 mismatch on segment_id=9041 "
        f"(expected=0x8F41C20B, observed=0x00000000) because `fsync_before_rename` was set to 0 in profile `fast_ci`!\n"
    )
    return "".join(chunks)


def _worst_ngram_repeat_ratio(text: str, n: int = 8, window_words: int = 240) -> float:
    words = text.split()
    if len(words) < n * 3:
        return 0.0
    worst = 0.0
    step = max(1, window_words // 2)
    for start in range(0, max(1, len(words) - n), step):
        sub = words[start : start + window_words]
        if len(sub) < n * 3:
            continue
        ngrams = [tuple(sub[i : i + n]) for i in range(len(sub) - n + 1)]
        rep = 1.0 - (len(set(ngrams)) / max(1, len(ngrams)))
        if rep > worst:
            worst = rep
    return round(worst, 4)


def build_cases() -> list[dict[str, Any]]:
    log_32k = _make_synthetic_repetitive_log(115_000, "build-linux-arm64")
    log_48k = _make_synthetic_repetitive_log(175_000, "distributed-kv-raft")
    log_64k = _make_synthetic_repetitive_log(230_000, "nvme-btree-compaction")
    question = (
        "Inspect the CI log above, identify the exact file, line number, `segment_id`, and configuration flag "
        "that caused the fatal assertion failure, and give a concise 4-bullet fix."
    )
    patch_tool = {
        "name": "patch_config",
        "description": "Update a boolean or integer config key in a profile file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "profile": {"type": "string"},
                "key": {"type": "string"},
                "value": {"type": "integer"},
            },
            "required": ["profile", "key", "value"],
        },
    }
    return [
        {
            "id": "anth_disabled_t0_32k",
            "desc": "thinking=disabled (effort=50), temp=0.0, ~32k repetitive log",
            "payload": {
                "max_tokens": 4096,
                "temperature": 0.0,
                "thinking": {"type": "disabled"},
                "messages": [{"role": "user", "content": f"<ci_log>\n{log_32k}\n</ci_log>\n\n{question}"}],
            },
        },
        {
            "id": "anth_enabled_unset_t0_48k",
            "desc": "thinking=enabled (effort unset), temp=0.0, ~48k repetitive log",
            "payload": {
                "max_tokens": 12288,
                "temperature": 0.0,
                "thinking": {"type": "enabled", "budget_tokens": 8192},
                "messages": [{"role": "user", "content": f"<ci_log>\n{log_48k}\n</ci_log>\n\n{question}"}],
            },
        },
        {
            "id": "anth_enabled_unset_t10_48k",
            "desc": "thinking=enabled (effort unset), temp=1.0 top_p=1.0 (recipe default!), ~48k repetitive log",
            "payload": {
                "max_tokens": 12288,
                "temperature": 1.0,
                "top_p": 1.0,
                "thinking": {"type": "enabled", "budget_tokens": 8192},
                "messages": [{"role": "user", "content": f"<ci_log>\n{log_48k}\n</ci_log>\n\n{question}"}],
            },
        },
        {
            "id": "anth_enabled_high_t06_48k",
            "desc": "thinking=enabled, effort=high (75), temp=0.6, ~48k repetitive log",
            "payload": {
                "max_tokens": 12288,
                "temperature": 0.6,
                "thinking": {"type": "enabled", "budget_tokens": 8192},
                "output_config": {"effort": "high"},
                "messages": [{"role": "user", "content": f"<ci_log>\n{log_48k}\n</ci_log>\n\n{question}"}],
            },
        },
        {
            "id": "anth_adaptive_max_t10_64k",
            "desc": "thinking=adaptive, effort=max (100), temp=1.0, ~64k repetitive log",
            "payload": {
                "max_tokens": 12288,
                "temperature": 1.0,
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "max"},
                "messages": [{"role": "user", "content": f"<ci_log>\n{log_64k}\n</ci_log>\n\n{question}"}],
            },
        },
        {
            "id": "anth_multiturn_tool_roundtrip_t0_32k",
            "desc": "True multi-turn user -> assistant(thinking+tool_use) -> user(tool_result), temp=0.0, ~32k log",
            "payload": {
                "max_tokens": 8192,
                "temperature": 0.0,
                "thinking": {"type": "enabled", "budget_tokens": 4096},
                "output_config": {"effort": "high"},
                "tools": [patch_tool],
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"<ci_log>\n{log_32k}\n</ci_log>\n\n"
                            "Find the broken config flag in the CI log, call `patch_config` to enable it, "
                            "and then summarize the root cause (`segment_id` and file/line) once patched."
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": "Scanning the CI log for FATAL-ASSERT: wal_compactor.c:419 failed on segment_id=9041 because fsync_before_rename=0 in profile fast_ci. Let's call patch_config.",
                                "signature": "sig_cleanroom_1",
                            },
                            {
                                "type": "tool_use",
                                "id": "toolu_cleanroom_01",
                                "name": "patch_config",
                                "input": {"profile": "fast_ci", "key": "fsync_before_rename", "value": 1},
                            },
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_cleanroom_01",
                                "content": "OK: Updated profile=fast_ci fsync_before_rename=1; re-ran test_checkpoint_idempotency -> 16/16 shards PASSED.",
                            }
                        ],
                    },
                ],
            },
        },
    ]


async def run_one(client: httpx.AsyncClient, base_url: str, model: str, case: dict[str, Any]) -> dict[str, Any]:
    body = {"model": model, **case["payload"]}
    t0 = time.perf_counter()
    resp: httpx.Response | None = None
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            resp = await client.post(
                f"{base_url.rstrip('/')}/v1/messages",
                json=body,
                headers={"anthropic-version": "2023-06-01", "x-api-key": "dummy"},
                timeout=360.0,
            )
            break
        except (httpx.HTTPError, OSError) as exc:
            last_exc = exc
            if attempt == 3:
                raise
            await asyncio.sleep(4.0 * (attempt + 1))
    assert resp is not None or last_exc is not None
    if resp is None:
        raise RuntimeError(f"antirep request failed: {last_exc}")
    status = resp.status_code
    data = resp.json()
    dt = round(time.perf_counter() - t0, 2)
    if status != 200:
        return {"id": case["id"], "status": status, "error": str(data)[:400], "passed": False, "wall_s": dt}

    blocks = data.get("content") or []
    think_txt = "\n".join(str(b.get("thinking") or "") for b in blocks if b.get("type") == "thinking")
    text_txt = "\n".join(str(b.get("text") or "") for b in blocks if b.get("type") == "text")
    tool_uses = [b for b in blocks if b.get("type") == "tool_use"]
    usage = data.get("usage") or {}
    out_toks = int(usage.get("output_tokens") or 0)
    in_toks = int(usage.get("input_tokens") or 0)
    stop_reason = str(data.get("stop_reason") or "")

    rep_think = _worst_ngram_repeat_ratio(think_txt, n=8)
    rep_text = _worst_ngram_repeat_ratio(text_txt, n=8)
    worst_rep = max(rep_think, rep_text)

    combined = (think_txt + "\n" + text_txt + "\n" + json.dumps(tool_uses)).lower()
    found_needle = ("9041" in combined and "fsync_before_rename" in combined)
    no_loop = worst_rep < 0.18 and stop_reason != "max_tokens"
    passed = bool(found_needle and no_loop)

    return {
        "id": case["id"],
        "desc": case["desc"],
        "status": status,
        "passed": passed,
        "found_needle": found_needle,
        "stop_reason": stop_reason,
        "input_tokens": in_toks,
        "output_tokens": out_toks,
        "worst_8gram_repeat_ratio": worst_rep,
        "rep_think": rep_think,
        "rep_text": rep_text,
        "tool_calls": len(tool_uses),
        "wall_s": dt,
    }


async def amain() -> None:
    ap = argparse.ArgumentParser(description="Clean-room /v1/messages long-context & effort anti-repetition gate")
    ap.add_argument("--base-url", default="http://127.0.0.1:18092")
    ap.add_argument("--model", default="")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    async with httpx.AsyncClient() as client:
        model = args.model
        if not model:
            r = await client.get(f"{args.base_url.rstrip('/')}/v1/models", timeout=30.0)
            md = r.json()
            model = md["data"][0]["id"]
        sem = asyncio.Semaphore(args.concurrency)
        cases = build_cases()

        async def _guarded(c: dict[str, Any]) -> dict[str, Any]:
            async with sem:
                res = await run_one(client, args.base_url, model, c)
                print(
                    f"[antirep] {res['id']}: pass={res['passed']} stop={res.get('stop_reason')} "
                    f"in={res.get('input_tokens')} out={res.get('output_tokens')} "
                    f"rep8={res.get('worst_8gram_repeat_ratio')} ({res['wall_s']}s)",
                    flush=True,
                )
                return res

        results = await asyncio.gather(*(_guarded(c) for c in cases))

    n_pass = sum(1 for r in results if r["passed"])
    summary = {
        "suite": "anthropic_messages_antirep_v1",
        "base_url": args.base_url,
        "model": model,
        "passed": n_pass,
        "total": len(results),
        "all_passed": n_pass == len(results),
        "max_8gram_repeat_ratio": max(float(r.get("worst_8gram_repeat_ratio", 1.0)) for r in results),
        "results": results,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[antirep-summary] {n_pass}/{len(results)} passed -> {out_p}", flush=True)
    if n_pass != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(amain())
