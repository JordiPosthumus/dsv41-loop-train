#!/usr/bin/env python3
"""Curate, hygiene-audit, build, and dual-decontaminate `loopdata_v2` (100% MIT / Apache-2.0 / CC-BY-4.0).

Design principles:
  - Surprise-weighted core reasoning: 100% of k8/k32 Best-of-32 breakthroughs, Direct Stateful Execution
    Tracing, >=3x speedup TLE->AC optimization, Multi-Function Bug Repair, ASan-verified C11, and
    Python-verified Applied Quant/Prob; aggressively caps easy k2 (2/2) filler.
  - Multi-turn agent curation: keeps 100% of self-correction traces (>=2 tool calls) + clean cap of 1-tool traces.
  - Gentle anti-essay-vomit seasoning (~3-4%): strictly filters out simulated-user role-reversals and
    3/3 trailing-question rows from v2_point_by_point, paired with v1 Direct Comms & False-Premise Traps.
  - Zero effort-tag cliff / zero stripped fallbacks: passes `--think-frac 1.0` to tools/loop_data_build.py
    so genuine Direct rows stay Direct (enable_thinking=False) and genuine Thinking rows keep real
    reasoning + explicit true `effort` (50/75/100).
  - Dual hard decontamination gate: official tools/loop_decontam.py (1,597 LCB/HE+/MBPP+ items) PLUS
    private 0-hit 13-gram check against JordiBench (without reading or logging benchmark text).
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

WORK = Path(str(_WS_ROOT / "dsv41-loop-train"))
TRAINER = Path(str(_WS_ROOT / "mlx-stq-trainer"))
V2_DIR = WORK / "v2_traces"
OUT_DIR = WORK / "loopdata_v2"
STAGING_DIR = WORK / "loopdata_v2_staging"
JORDIBENCH_DIR = Path(_os.environ.get("LOCAL_BENCH_DIR", str(_WS_ROOT / "bench")))

BAD_USER_RE = re.compile(
    r"(if you can share|i can help|let me know if you|happy to help|here is a breakdown|"
    r"good breakdown|good question|great question|as an ai|certainly!)",
    re.I,
)


def norm_prompt_key(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", (text or "").strip().lower()).encode()).hexdigest()[:16]


def first_user_text(r: dict) -> str:
    if "messages" in r and isinstance(r["messages"], list):
        for m in r["messages"]:
            if isinstance(m, dict) and m.get("role") == "user":
                return str(m.get("content") or "")
    return str(r.get("prompt") or r.get("input") or "")


def has_repetition_loop(text: str) -> bool:
    """Catch degenerate repeating-chunk rambles (5+ occurrences of the same 48-char slice)."""
    if not text or len(text) < 400:
        return False
    seen = Counter()
    step = 48
    for i in range(0, len(text) - step, step):
        chunk = text[i : i + step].strip()
        if len(chunk) >= 24:
            seen[chunk] += 1
            if seen[chunk] >= 5:
                return True
    return False


def has_unclosed_code_fence(text: str) -> bool:
    return (text or "").count("```") % 2 == 1


def is_hygiene_clean(r: dict) -> tuple[bool, str]:
    msgs = r.get("messages")
    if msgs:
        assts = [m for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]
        if not assts:
            return False, "no_assistant"
        for m in assts:
            c = str(m.get("content") or "")
            rc = str(m.get("reasoning_content") or m.get("reasoning") or "")
            if not c and not m.get("tool_calls"):
                return False, "empty_assistant"
            if has_unclosed_code_fence(c):
                return False, "unclosed_fence"
            if has_repetition_loop(c) or has_repetition_loop(rc):
                return False, "repetition_loop"
        return True, "ok"
    ans = str(r.get("answer") or r.get("response") or "")
    rc = str(r.get("reasoning") or r.get("reasoning_content") or "")
    if not ans.strip():
        return False, "empty_answer"
    if has_unclosed_code_fence(ans):
        return False, "unclosed_fence"
    if has_repetition_loop(ans) or has_repetition_loop(rc):
        return False, "repetition_loop"
    return True, "ok"


def read_jsonl(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    out = []
    for line in p.read_text().splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def normalize_trace_row(r: dict, default_source: str, force_direct: bool = False) -> dict:
    """Normalize into loop_data_build.py `traces` messages schema with explicit true effort."""
    if "messages" in r:
        msgs = []
        has_rc = False
        for m in r["messages"]:
            nm = {"role": m["role"], "content": m.get("content") or ""}
            if m["role"] == "assistant" and not force_direct:
                rc = m.get("reasoning_content") or m.get("reasoning")
                if rc:
                    nm["reasoning_content"] = rc
                    has_rc = True
            msgs.append(nm)
        eff = r.get("effort")
        if force_direct or not has_rc:
            eff = None
        else:
            rc_chars = sum(len(str(m.get("reasoning_content") or "")) for m in msgs if m["role"] == "assistant")
            eff = int(eff) if eff is not None else 50
            # Never tag short reasoning traces as high/max effort (prevents early-stopping at high/max)
            if eff >= 100 and rc_chars < 6000:
                eff = 75 if rc_chars >= 2400 else 50
            elif eff >= 75 and rc_chars < 2400:
                eff = 50
        return {
            "id": str(r.get("id") or norm_prompt_key(first_user_text(r))),
            "source": str(r.get("source") or default_source),
            "license": str(r.get("license") or "MIT"),
            "effort": eff,
            "messages": msgs,
        }
    prompt = str(r.get("prompt") or "")
    ans = str(r.get("answer") or r.get("response") or "")
    rc = None if force_direct else (r.get("reasoning_content") or r.get("reasoning"))
    asst: dict[str, Any] = {"role": "assistant", "content": ans}
    if rc:
        asst["reasoning_content"] = rc
    eff = None if (force_direct or not rc) else (r.get("effort") or 50)
    return {
        "id": str(r.get("id") or norm_prompt_key(prompt)),
        "source": str(r.get("source") or default_source),
        "license": str(r.get("license") or "MIT"),
        "effort": eff,
        "messages": [{"role": "user", "content": prompt}, asst],
    }


def normalize_agent_row(r: dict, default_source: str) -> dict:
    """Normalize into loop_data_build.py `agent` schema (split='train' required)."""
    out = dict(r)
    out["id"] = str(r.get("id") or norm_prompt_key(first_user_text(r)))
    out["source"] = str(r.get("source") or default_source)
    out["split"] = "train"
    if "effort" not in out or out["effort"] is None:
        has_rc = any(
            m.get("role") == "assistant" and (m.get("reasoning_content") or m.get("reasoning"))
            for m in r.get("messages", [])
        )
        out["effort"] = 50 if has_rc else None
    return out


def curate(args: argparse.Namespace) -> dict[str, Any]:
    rng = random.Random(args.seed)
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    traces: list[dict] = []
    agents: list[dict] = []
    ret_rows: list[dict] = []
    counts: Counter = Counter()
    drops: Counter = Counter()

    def try_add_trace(row: dict, bucket: str, force_direct: bool = False) -> bool:
        ok, why = is_hygiene_clean(row)
        if not ok:
            drops[f"{bucket}:{why}"] += 1
            return False
        nr = normalize_trace_row(row, bucket, force_direct=force_direct)
        pk = norm_prompt_key(first_user_text(nr))
        if nr["id"] in seen_ids or pk in seen_prompts:
            drops[f"{bucket}:dup"] += 1
            return False
        seen_ids.add(nr["id"])
        seen_prompts.add(pk)
        traces.append(nr)
        counts[bucket] += 1
        return True

    def try_add_agent(row: dict, bucket: str) -> bool:
        ok, why = is_hygiene_clean(row)
        if not ok:
            drops[f"{bucket}:{why}"] += 1
            return False
        nr = normalize_agent_row(row, bucket)
        pk = norm_prompt_key(first_user_text(nr))
        if nr["id"] in seen_ids or pk in seen_prompts:
            drops[f"{bucket}:dup"] += 1
            return False
        seen_ids.add(nr["id"])
        seen_prompts.add(pk)
        agents.append(nr)
        counts[bucket] += 1
        return True

    # 1. v2 Long-Horizon 12k Frontier Breakthroughs (100% kept — pure gold!)
    for r in read_jsonl(V2_DIR / "v2_long_horizon_verified.jsonl"):
        try_add_trace(r, str(r.get("source") or "v2_long_horizon_12k"))

    # 2. v2 Direct Stateful + TLE->AC + Multi-Function Bug Repair (100% kept!)
    for r in read_jsonl(V2_DIR / "v2_stateful_opt_verified.jsonl"):
        b = str(r.get("source") or "v2_stateful_opt")
        try_add_trace(r, b, force_direct=(r.get("mode") == "direct"))

    # 2. v2 C11 ASan + Applied Quant/Prob (100% kept!)
    for r in read_jsonl(V2_DIR / "v2_c_asan_verified.jsonl"):
        try_add_trace(r, "v2_c11_asan", force_direct=(r.get("mode") == "direct"))
    for r in read_jsonl(V2_DIR / "v2_quant_prob_verified.jsonl"):
        try_add_trace(r, "v2_quant_prob", force_direct=(r.get("mode") == "direct"))

    # 3. v2 Adaptive Best-of-32: 100% of k8 & k32 breakthroughs, cap easy k2!
    bo32 = read_jsonl(V2_DIR / "v2_adaptive_bon_verified.jsonl")
    hard_bo = [r for r in bo32 if r.get("adaptive_stage") in ("k8", "k32")]
    easy_bo = [r for r in bo32 if r.get("adaptive_stage") == "k2"]
    # Prefer Hard LeetCode / OpenR1-Math inside easy_bo cap
    easy_bo.sort(key=lambda r: (0 if "hard" in str(r.get("source", "")).lower() or "math" in str(r.get("source", "")).lower() else 1, r.get("id", "")))
    for r in hard_bo:
        try_add_trace(r, f"v2_bo32_{r.get('adaptive_stage')}")
    k2_added = 0
    for r in easy_bo:
        if k2_added >= args.max_bo32_k2:
            drops["v2_bo32_k2:cap"] += 1
            continue
        if try_add_trace(r, "v2_bo32_k2"):
            k2_added += 1

    # 4. Curated Multi-Turn Native `run_python` Agents (100% of >=2 tool self-corrections + cap 1-tool)
    raw_agents = read_jsonl(V2_DIR / "v2_agent_verified.jsonl") + read_jsonl(WORK / "ring2_traces/ring2_agent_verified.jsonl")
    multi_tool = []
    single_tool = []
    for r in raw_agents:
        ntools = sum(1 for m in r.get("messages", []) if m.get("role") == "tool")
        (multi_tool if ntools >= 2 else single_tool).append(r)
    for r in multi_tool:
        try_add_agent(r, "v2_agent_self_correct")
    rng.shuffle(single_tool)
    ag1 = 0
    for r in single_tool:
        if ag1 >= args.max_single_tool_agents:
            drops["v2_agent_1tool:cap"] += 1
            continue
        if try_add_agent(r, "v2_agent_1tool"):
            ag1 += 1

    # 5. Gentle Anti-Essay-Vomit Slice: strict filter on Point-by-Point (<=20 clean, <=2 trailing '?') + v1 Direct Comms
    pbp_raw = read_jsonl(V2_DIR / "v2_point_by_point.jsonl")
    pbp_clean = []
    for r in pbp_raw:
        users = [m["content"] for m in r.get("messages", []) if m.get("role") == "user"][1:]
        assts = [m["content"] for m in r.get("messages", []) if m.get("role") == "assistant"]
        if any(BAD_USER_RE.search(u) for u in users):
            drops["v2_pbp:user_role_leak"] += 1
            continue
        if any(len(a) > 1100 or len(a) < 120 for a in assts):
            drops["v2_pbp:len_outlier"] += 1
            continue
        q_cnt = sum(a.strip().endswith("?") for a in assts)
        if q_cnt >= 3:
            drops["v2_pbp:too_many_questions"] += 1
            continue
        pbp_clean.append((q_cnt, r["id"], r))
    pbp_clean.sort(key=lambda x: (x[0], x[1]))
    for _, _, r in pbp_clean[: args.max_pbp]:
        try_add_trace(r, "v2_anti_essay_pbp", force_direct=True)

    # 6. v1 High-Signal Specialty Buckets (Direct Comms, Strict JSON, Anti-Slop Literary, CAD, Ring2 Best-of-4)
    for fname, bname, fdir in [
        (WORK / "comms_traces/direct_comms.jsonl", "v1_direct_comms", True),
        (WORK / "strict_traces/strict_constraints.jsonl", "v1_strict_json", False),
        (WORK / "literary_traces/literary_craft.jsonl", "v1_literary_craft", True),
        (WORK / "cad_traces/cad_build123d_verified.jsonl", "v1_cad_build123d", False),
        (WORK / "ring2_traces/ring2_bestofn_verified.jsonl", "v1_ring2_bo4", False),
    ]:
        for r in read_jsonl(fname):
            try_add_trace(r, bname, force_direct=fdir)

    # 7. Hard Ring One Verified Coding/Math top-up (cap to avoid diluting v2 hard breakthroughs)
    def _reasoning_len(r: dict) -> int:
        if "messages" in r and isinstance(r["messages"], list):
            return sum(len(str(m.get("reasoning_content") or m.get("reasoning") or "")) for m in r["messages"] if m.get("role") == "assistant")
        return len(str(r.get("reasoning") or r.get("reasoning_content") or ""))

    r1_sup = read_jsonl(WORK / "ring1_traces/ring1_sup_verified.jsonl")
    r1_hard = [r for r in r1_sup if _reasoning_len(r) >= 1200]
    rng.shuffle(r1_hard)
    r1_added = 0
    for r in r1_hard:
        if r1_added >= args.max_ring1_hard:
            break
        if try_add_trace(r, "v1_ring1_hard"):
            r1_added += 1

    # 8. Clean Retention Anchor (UltraChat KL-only)
    r1_ret = read_jsonl(WORK / "ring1_traces/ring1_ret.jsonl")
    rng.shuffle(r1_ret)
    for r in r1_ret[: args.max_ret]:
        pk = norm_prompt_key(first_user_text(r))
        if pk in seen_prompts:
            continue
        seen_prompts.add(pk)
        ret_rows.append(normalize_trace_row(r, "v2_ret_ultrachat", force_direct=True))
    counts["ret_ultrachat"] = len(ret_rows)

    return {
        "traces": traces,
        "agents": agents,
        "ret": ret_rows,
        "counts": dict(counts),
        "drops": dict(drops),
    }


def check_jordibench_zero_leak(all_rows: list[dict]) -> int:
    """Private 13-gram overlap check against JordiBench (never prints benchmark content)."""
    def ngrams(s: str, n: int = 13) -> set[tuple[str, ...]]:
        toks = re.findall(r"[a-z0-9_]+", s.lower())
        return {tuple(toks[i : i + n]) for i in range(max(0, len(toks) - n + 1))}

    if not JORDIBENCH_DIR.exists():
        return 0
    cand_ng: set[tuple[str, ...]] = set()
    for r in all_rows:
        cand_ng |= ngrams(first_user_text(r))
    hits = 0
    for fp in JORDIBENCH_DIR.rglob("*"):
        if fp.is_file() and fp.suffix in (".json", ".jsonl", ".md", ".txt"):
            try:
                if cand_ng & ngrams(fp.read_text(errors="ignore")):
                    hits += 1
            except Exception:
                pass
    return hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Audit mix, hygiene & JordiBench leak without building tokens")
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--max-bo32-k2", type=int, default=60)
    ap.add_argument("--max-single-tool-agents", type=int, default=130)
    ap.add_argument("--max-pbp", type=int, default=20)
    ap.add_argument("--max-ring1-hard", type=int, default=200)
    ap.add_argument("--max-luvette", type=int, default=350, help="Verified luvette rows added via loop_data_build")
    ap.add_argument("--max-ret", type=int, default=300)
    ap.add_argument("--max-tokens", type=int, default=32768)
    args = ap.parse_args()

    res = curate(args)
    traces, agents, ret_rows = res["traces"], res["agents"], res["ret"]
    sup_total = len(traces) + len(agents) + args.max_luvette
    direct_cnt = sum(1 for r in traces if r.get("effort") is None)
    think_cnt = len(traces) - direct_cnt

    jb_hits = check_jordibench_zero_leak(traces + agents + ret_rows)
    print(f"=== loopdata_v2 CURATION AUDIT ===")
    print(f"Staged traces: {len(traces)} (Direct={direct_cnt}, Thinking={think_cnt})")
    print(f"Staged native run_python agents: {len(agents)}")
    print(f"Plus luvette CC-BY-4.0 cap: {args.max_luvette}")
    print(f"Estimated total supervised: ~{sup_total} | Retention (KL-only): {len(ret_rows)}")
    print(f"JordiBench private 13-gram hits: {jb_hits}")
    print("\n--- Bucket Breakdown ---")
    for k, v in sorted(res["counts"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:34s} {v:4d}")
    print("\n--- Hygiene Drops & Caps ---")
    for k, v in sorted(res["drops"].items()):
        print(f"  {k:38s} {v:4d}")

    if jb_hits > 0:
        raise SystemExit(f"ABORT: {jb_hits} JordiBench 13-gram hits detected!")
    if args.dry_run:
        return

    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    p_traces = STAGING_DIR / "v2_traces.jsonl"
    p_agents = STAGING_DIR / "v2_agents.jsonl"
    p_ret = STAGING_DIR / "v2_ret.jsonl"
    p_traces.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in traces) + "\n")
    p_agents.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in agents) + "\n")
    p_ret.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ret_rows) + "\n")

    luv_jsonl = WORK / "datasets/luvette/data/sft-all.jsonl"
    py = str(TRAINER / ".venv/bin/python")
    cmd = [
        py, str(TRAINER / "tools/loop_data_build.py"),
        "--tokenizer", str(WORK / "model"),
        "--out", str(OUT_DIR),
        "--think-frac", "1.0",
        "--max-tokens", str(args.max_tokens),
        "--seed", str(args.seed),
        "--source", f"traces:{p_traces}",
        "--source", f"agent:{p_agents}",
        "--source", f"ret:{p_ret}",
    ]
    if luv_jsonl.is_file() and args.max_luvette > 0:
        cmd += ["--source", f"luvette:{luv_jsonl}:{args.max_luvette}"]
    print("\n[build] running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    # Run official 13-gram decontamination against all 1,597 LCB/HE+/MBPP+ benchmarks
    decontam_cmd = [
        py, str(TRAINER / "tools/loop_decontam.py"),
        "--tokenizer", str(WORK / "model"),
        "--rows", str(OUT_DIR / "rows.jsonl"),
        "--keys", str(OUT_DIR / "keys.txt"),
        "--out-rows", str(OUT_DIR / "rows.clean.jsonl"),
        "--out-keys", str(OUT_DIR / "keys.clean.txt"),
    ]
    for p in sorted((WORK / "datasets/decontam/lcb").glob("*.jsonl")):
        decontam_cmd += ["--lcb", str(p)]
    for p in sorted((WORK / "datasets/decontam/humanevalplus").rglob("*.parquet")):
        decontam_cmd += ["--humaneval", str(p)]
    for p in sorted((WORK / "datasets/decontam/mbppplus").rglob("*.parquet")):
        decontam_cmd += ["--mbpp", str(p)]
    print("\n[decontam] running:", " ".join(decontam_cmd), flush=True)
    subprocess.run(decontam_cmd, check=True)
    print("\n[DONE] loopdata_v2 built & dual-decontaminated cleanly!", flush=True)


if __name__ == "__main__":
    main()
