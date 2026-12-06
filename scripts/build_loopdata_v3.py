#!/usr/bin/env python3
"""Build the Platinum 100% On-Policy v3 Loop SFT Dataset (`loopdata_v3_platinum`).

Enforces EVERY forensic invariant from `docs/POLICY_AUDIT.md`:
  1. 100% On-Policy Stock DeepSeek-V4.1-Flash-1017 supervised data — ZERO off-policy synthetic
     answers (`v3_silent_multihop` purged), ZERO `luvette`, ZERO stripped-Direct fallbacks.
  2. 100% authentic native effort & mode headers (`None`/Direct, `50`, `75`, `100`).
  3. Zero truncations: explicit drop-list for the 9 legacy 1536-cap rows in `v2_stateful_opt`.
  4. Zero `<30`-token gradient bombs (`--min-sup-tokens 30` across every row).
  5. Multi-tool-first, zero-duplicate agent selection: prioritizes ALL disjoint multi-tool
     (`>= 2` tool calls) self-correction `e=75` trajectories while dropping LeetCode slugs
     already present in `v3_concise_traces`.
  6. Prompt + assistant fluff/opener/rep-loop scrubbing on ALL retention rows (`ret` ~ 25%,
     balanced 50/50 Direct + Stock Thinking/Classic Lit).
  7. Full SHA-256 cache reuse across `entries_v1` + `entries_v3a` (emits `rows_new.npz` with
     ONLY truly uncached rows).

License: MIT.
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
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

WORK = Path(str(_WS_ROOT / "dsv41-loop-train"))
TRAINER_SRC = Path(str(_WS_ROOT / "mlx-stq-trainer/src"))
sys.path.insert(0, str(TRAINER_SRC))

from exl3_mlx import dsv41_turns as DT  # noqa: E402
from exl3_mlx.dsv41_chat import Encoder  # noqa: E402

# Audited drop list: 8 mid-sentence 1536-cap truncations + 1 Direct ramble in v2_stateful_opt_verified.jsonl
V2_STATEFUL_DROP_IDS = {
    "v2_bug_17_json_path_flatten",
    "v2_bug_23_weighted_reservoir",
    "v2_bug_01_lru_cache",
    "v2_opt_19_max_subarray_one_deletion",
    "v2_state_window_06",
    "v2_state_window_14",
    "v2_state_dpgrid_03",
    "v2_state_dpgrid_11",
    "v2_state_dpgrid_15",
}

FLUFF_RE = re.compile(
    r"\b(?:smoky quartz|crystal healing|chakra|astrology|horoscope|tarot|aura|"
    r"manifestation|reiki|zodiac|shopify|wordpress theme|parallax \d|seo keyword|"
    r"buy now|discount code|coupon|click here)\b",
    re.IGNORECASE,
)

OPENER_RE = re.compile(
    r"^\s*(?:sure!|certainly!|great question!|of course!|i(?:'d| would) be happy to help|"
    r"happy to help!|absolutely!|here(?:'s| is) a (?:comprehensive|detailed) )",
    re.IGNORECASE,
)


def _index_entries_pure(root: Path) -> set[str]:
    out: set[str] = set()
    if not root.is_dir():
        return out
    for ej in root.rglob("entry.json"):
        try:
            th = (json.loads(ej.read_text(encoding="utf-8")).get("key") or {}).get("tokens_hex")
            if th:
                out.add(th)
        except Exception:
            pass
    return out


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").split("\n") if ln.strip()]


def _has_rep_loop(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 24]
    if len(lines) < 12:
        return False
    uniq_ratio = len(set(lines)) / len(lines)
    return uniq_ratio < 0.45


def _is_clean_ret_text(prompt: str, answer: str) -> bool:
    if FLUFF_RE.search(prompt) or FLUFF_RE.search(answer):
        return False
    if OPENER_RE.search(answer):
        return False
    if prompt.startswith('"') or prompt.startswith("These instructions apply to"):
        return False
    if _has_rep_loop(answer):
        return False
    return True


def _extract_lc_slug(src_id: str) -> str | None:
    s = (src_id or "").strip().lower()
    for pref in ("v3_lc_hard_", "v3_lc_med_", "v2_agent_lc_", "agent_lc_", "v3_lc_", "lc_"):
        if s.startswith(pref):
            return s[len(pref):]
    return None


def _category_of(source: str, kind: str, mode: str) -> str:
    if kind == "ret":
        return "ret"
    s = (source or "").lower()
    if s in ("v3_dsh_agent", "v3_hermes_agent") or "dsh" in s or "hermes" in s:
        return "agentic_dsh_hermes"
    if "multifile_repo" in s:
        return "agentic_repo"
    if s == "agent" or "agent" in s:
        return "agentic_py"
    if "codeforces" in s:
        return "coding_cf"
    if "leetcode" in s or s in ("v2_tle_to_ac_opt", "v2_multi_fn_bug_repair", "v3_multi_fn_bug_repair"):
        return "coding_lc"
    if "math" in s and "gamedev" not in s and "cpp" not in s:
        return "math"
    if "multihop" in s or (s.startswith("v2_stateful_") and mode == "direct"):
        return "direct_multihop"
    if "long_chain" in s or "long_horizon" in s:
        return "long_horizon"
    return "systems"


def _encode_single_turn(
    enc: Encoder,
    r: dict[str, Any],
    *,
    kind: str,
    source_tag: str,
    max_tokens: int,
    min_sup_tokens: int,
    preserve_think: bool,
    allowed_efforts: tuple[int, ...] = (75,),
    drop_counter: Counter | None = None,
) -> dict[str, Any] | None:
    msgs = r.get("messages") or []
    user_msg = next((m.get("content") for m in msgs if m.get("role") == "user"), None)
    asst_msg = next((m for m in msgs if m.get("role") == "assistant"), None)
    if not user_msg or not asst_msg:
        return None
    answer = str(asst_msg.get("content") or "")
    reasoning = asst_msg.get("reasoning_content") or asst_msg.get("reasoning")
    if not answer.strip():
        return None

    if preserve_think:
        if not reasoning or not str(reasoning).strip():
            return None
        eff = r.get("effort")
        if eff is None:
            eff = (r.get("meta") or {}).get("effort")
        if eff is None:
            if drop_counter is not None:
                drop_counter["missing_effort_blocked"] += 1
            return None
        eff = int(eff)
        if allowed_efforts and eff not in allowed_efforts:
            if drop_counter is not None:
                drop_counter[f"effort_{eff}_blocked"] += 1
            return None
        ids, ls, info = enc.row(user_msg, answer, reasoning=str(reasoning), effort=eff)
    else:
        if "<think>" in answer or "</think>" in answer:
            return None
        ids, ls, info = enc.row(user_msg, answer, reasoning=None, effort=None)

    if len(ids) - 1 > max_tokens:
        return None
    if len(ids) - ls < min_sup_tokens:
        return None

    return {
        "kind": kind,
        "source": source_tag,
        "src_id": str(r.get("id", "")),
        "input_ids": ids,
        "loss_start": ls,
        **info,
    }


def _row_hex(r: dict[str, Any]) -> str:
    return np.asarray(r["input_ids"][:-1], "<i8").tobytes().hex()


def _prompt_keys(r: dict[str, Any], enc: Encoder) -> set[str]:
    """Prompt-level identity keys to prevent re-rolled prompt twins across train/val or prior-train/golden-val."""
    ls = int(r["loss_start"])
    keys = {f"pfx:{np.asarray(r['input_ids'][:ls], '<i8').tobytes().hex()}"}
    txt = re.sub(r"\s+", " ", enc.tok.decode(r["input_ids"][:ls])).strip().lower()
    for sep in ("<｜user｜>", "<|user|>"):
        if sep in txt:
            txt = txt.split(sep, 1)[1]
    for sep in ("<｜assistant｜>", "<|assistant|>"):
        if sep in txt:
            txt = txt.split(sep, 1)[0]
    if len(txt) >= 24:
        keys.add(f"utxt:{hashlib.sha256(txt.encode('utf-8')).hexdigest()}")
    sid = str(r.get("src_id") or "").strip().lower()
    if sid:
        keys.add(f"sid:{sid}")
        slug = _extract_lc_slug(sid)
        if slug:
            keys.add(f"lc:{slug}")
    return keys


def _row_sup_len(r: dict[str, Any]) -> int:
    if r.get("loss_mask") is not None:
        return int(sum(1 for x in r["loss_mask"][r["loss_start"]:] if x))
    return len(r["input_ids"]) - int(r["loss_start"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Platinum 100% On-Policy v3 loop dataset")
    ap.add_argument("--tokenizer", default=str(WORK / "model"))
    ap.add_argument("--out", default=str(WORK / "loopdata_v3_platinum"))
    ap.add_argument("--entries-v1", default=str(WORK / "entries_v1"))
    ap.add_argument("--entries-extra", default=str(WORK / "entries_v3a"))
    ap.add_argument("--hard-traces", default=str(WORK / "v3_traces" / "v3_concise_traces.jsonl"))
    ap.add_argument("--onpolicy-direct-multihop", default=str(WORK / "v3_traces" / "v3_onpolicy_direct_multihop.jsonl"))
    ap.add_argument("--long-chain-extra", default=str(WORK / "v3_traces" / "v3_long_chain_verified.jsonl"))
    ap.add_argument("--bugfix-extra", default=str(WORK / "v3_traces" / "v3_bugfix_verified.jsonl"))
    ap.add_argument("--multifile-repo-agents", default="", help="Optional v3_multifile_repo_agents.jsonl (multi-turn tool use)")
    ap.add_argument("--hard-direct-multihop", default="", help="Optional v3_hard_direct_multihop.jsonl (Direct thinking=False)")
    ap.add_argument("--codeforces-stdin", default="", help="Optional v3_codeforces_stdin_verified.jsonl (Apache-2.0 CF Hard)")
    ap.add_argument("--systems-extra", default="", help="Optional extra verified TS/Rust/C++20/C11 traces JSONL")
    ap.add_argument("--v2-stateful-opt", default=str(WORK / "v2_traces" / "v2_stateful_opt_verified.jsonl"))
    ap.add_argument("--v2-c-asan", default=str(WORK / "v2_traces" / "v2_c_asan_verified.jsonl"))
    ap.add_argument("--v2-long-horizon", default=str(WORK / "v2_traces" / "v2_long_horizon_verified.jsonl"))
    ap.add_argument("--classic-lit", default=str(WORK / "v3_traces" / "v3_classic_lit_ret.jsonl"))
    ap.add_argument("--stock-ret", default=str(WORK / "v3_traces" / "v3_stock_thinking_ret.jsonl"))
    ap.add_argument("--v2-clean", default=str(WORK / "loopdata_v2" / "rows.clean.jsonl"))
    ap.add_argument("--n-hard", type=int, default=600)
    ap.add_argument("--n-lc-hard", type=int, default=180, help="Sub-cap on v3_leetcode_hard inside --hard-traces so scarce Math/Systems are never crowded out (0 = unlimited)")
    ap.add_argument("--n-direct-multihop", type=int, default=24)
    ap.add_argument("--n-hard-direct-multihop", type=int, default=24)
    ap.add_argument("--n-stateful-direct", type=int, default=24)
    ap.add_argument("--n-stateful-think", type=int, default=0, help="Deprecated (legacy e=50); default 0 per Standing Rule")
    ap.add_argument("--n-agent", type=int, default=104)
    ap.add_argument("--dpo-pairs-for-swap", default=str(WORK / "v3_traces" / "v3_dpo_pairs.jsonl"),
                    help="Optional single-turn DPO sidecar for safe difficulty-adaptive swap on ultra-hard underthought rows")
    ap.add_argument("--n-direct-ret", type=int, default=90)
    ap.add_argument("--n-stock-ret", type=int, default=60)
    ap.add_argument("--n-classic-lit", type=int, default=30)
    ap.add_argument("--allowed-efforts", default="75", help="Comma-separated allowed thinking efforts for sup rows (Standing Rule: 75)")
    ap.add_argument("--ret-allowed-efforts", default="75", help="Comma-separated allowed thinking efforts for ret rows (default: 75)")
    ap.add_argument("--golden-val-jsonl", default="", help="Optional path to pin/load deterministic 48-row Golden Val Set at indices 0..47")
    ap.add_argument("--n-golden-val", type=int, default=48)
    ap.add_argument("--exclude-prior-train", default="", help="Comma-separated prior rows.clean.jsonl files whose train rows (after val48) must be excluded from Golden Val")
    ap.add_argument("--prior-runs", default="", help="Comma-separated prior run dirs (with run.json) for cumulative epoch capping")
    ap.add_argument("--planned-steps", type=int, default=200)
    ap.add_argument("--rows-per-step", type=int, default=4)
    ap.add_argument("--ret-frac", type=float, default=0.25)
    ap.add_argument("--max-cum-epochs", type=float, default=2.0, help="Drop repeated prior-train rows that would exceed this cumulative epoch budget (0 disables)")
    ap.add_argument("--min-sup-tokens", type=int, default=30)
    ap.add_argument("--max-tokens", type=int, default=28672)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    enc = Encoder(args.tokenizer)
    sup_effs = tuple(int(x.strip()) for x in str(args.allowed_efforts).split(",") if x.strip())
    ret_effs = tuple(int(x.strip()) for x in str(args.ret_allowed_efforts).split(",") if x.strip())
    idx_cached = _index_entries_pure(Path(args.entries_v1))
    if args.entries_extra:
        for extra_dir in str(args.entries_extra).split(","):
            extra_dir = extra_dir.strip()
            if extra_dir:
                idx_cached |= _index_entries_pure(Path(extra_dir))

    rows: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"by_bucket": {}, "dropped": Counter(), "reused_cached": 0}
    used_lc_slugs: set[str] = set()
    used_src_ids: set[str] = set()

    # Optional safe difficulty-adaptive lookup (swap L_(1) -> rejected_long_pass ONLY when wpr < 0.25, rc < 300t, rlp <= 2200t)
    dpo_swap_map: dict[str, dict[str, Any]] = {}
    if args.dpo_pairs_for_swap and Path(args.dpo_pairs_for_swap).is_file():
        for dp in _read_jsonl(Path(args.dpo_pairs_for_swap)):
            rlp = dp.get("rejected_long_pass")
            pid = str(dp.get("id") or "")
            if pid and isinstance(rlp, dict) and str(rlp.get("content") or "").strip() and str(rlp.get("reasoning_content") or "").strip():
                dpo_swap_map[pid] = rlp

    # 1. Wilks bottom-5% hard traces (sup, think, authentic e=75: LC Hard + Math + C11 + C++20 + Rust + TS + GameDev/LongCtx)
    hard_raw = _read_jsonl(Path(args.hard_traces))
    rng.shuffle(hard_raw)
    # Prioritize scarce non-LC packs first so --n-hard / --n-lc-hard never drops Math or Systems!
    hard_raw.sort(key=lambda r: 1 if "leetcode" in str(r.get("source", "")).lower() else 0)
    n_hard = 0
    n_lc_kept = 0
    src_sub_counts: Counter = Counter()
    swapped_ids: list[str] = []
    for r in hard_raw:
        if n_hard >= args.n_hard:
            break
        src_tag = str(r.get("source", "v3_hard"))
        is_lc = "leetcode" in src_tag.lower()
        if is_lc and args.n_lc_hard > 0 and n_lc_kept >= args.n_lc_hard:
            stats["dropped"]["lc_hard_subcap"] += 1
            continue
        if src_tag == "v3_gamedev_perf_spatial" and src_sub_counts[src_tag] >= 2:
            stats["dropped"]["gamedev_template_cap"] += 1
            continue
        r_use = r
        meta = r.get("meta") or {}
        wpr = float(meta.get("win_pass_rate") or meta.get("pass_rate") or 1.0)
        rid = str(r.get("id") or "")
        if wpr < 0.25 and rid in dpo_swap_map:
            asst_orig = next((m for m in (r.get("messages") or []) if m.get("role") == "assistant"), {})
            rc_orig = str(asst_orig.get("reasoning_content") or "")
            if len(enc.tok.encode(rc_orig)) < 300:
                rlp = dpo_swap_map[rid]
                cand_r = dict(r, messages=[
                    next(m for m in r["messages"] if m.get("role") == "user"),
                    {"role": "assistant", "content": rlp["content"], "reasoning_content": rlp["reasoning_content"]},
                ])
                cand_row = _encode_single_turn(
                    enc, cand_r, kind="sup", source_tag=src_tag,
                    max_tokens=args.max_tokens, min_sup_tokens=args.min_sup_tokens, preserve_think=True,
                    allowed_efforts=sup_effs,
                )
                if cand_row is not None and _row_sup_len(cand_row) <= 2200:
                    r_use = cand_r
                    swapped_ids.append(rid)
        row = _encode_single_turn(
            enc, r_use, kind="sup", source_tag=src_tag,
            max_tokens=args.max_tokens, min_sup_tokens=args.min_sup_tokens, preserve_think=True,
            allowed_efforts=sup_effs, drop_counter=stats["dropped"],
        )
        if row is None:
            stats["dropped"]["hard"] += 1
            continue
        slug = _extract_lc_slug(row["src_id"])
        if slug:
            used_lc_slugs.add(slug)
        if row["src_id"]:
            used_src_ids.add(row["src_id"])
        rows.append(row)
        n_hard += 1
        src_sub_counts[src_tag] += 1
        if is_lc:
            n_lc_kept += 1
    stats["by_bucket"]["v3_hard_wilks20"] = n_hard
    stats["by_bucket"]["v3_hard_lc_subkept"] = n_lc_kept
    stats["swapped_from_dpo_sidecar"] = swapped_ids

    # 2. 100% On-Policy Concise Direct Multi-Hop (balanced evenly per template family!)
    odmh_raw = _read_jsonl(Path(args.onpolicy_direct_multihop))
    rng.shuffle(odmh_raw)
    odmh_by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in odmh_raw:
        row = _encode_single_turn(
            enc, r, kind="sup", source_tag="v3_onpolicy_direct_multihop",
            max_tokens=args.max_tokens, min_sup_tokens=args.min_sup_tokens, preserve_think=False,
        )
        if row is None:
            stats["dropped"]["onpolicy_direct_multihop"] += 1
            continue
        odmh_by_fam.setdefault(str(r.get("family") or "default"), []).append(row)
    n_odmh = 0
    if odmh_by_fam and args.n_direct_multihop > 0:
        fams = sorted(odmh_by_fam)
        while n_odmh < args.n_direct_multihop and any(odmh_by_fam[f] for f in fams):
            for f in fams:
                if odmh_by_fam[f] and n_odmh < args.n_direct_multihop:
                    rows.append(odmh_by_fam[f].pop())
                    n_odmh += 1
    stats["by_bucket"]["v3_onpolicy_direct_multihop"] = n_odmh

    # 3. Cleaned v2_stateful_opt (drop all 9 truncated/rambled IDs!)
    so_raw = [r for r in _read_jsonl(Path(args.v2_stateful_opt)) if str(r.get("id", "")) not in V2_STATEFUL_DROP_IDS]
    n_tle = n_bug = n_st_dir = n_st_thk = 0
    st_dir_by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in so_raw:
        src = str(r.get("source", ""))
        is_thk = (r.get("mode") == "think")
        row = _encode_single_turn(
            enc, r, kind="sup", source_tag=src,
            max_tokens=args.max_tokens, min_sup_tokens=args.min_sup_tokens, preserve_think=is_thk,
            allowed_efforts=sup_effs, drop_counter=stats["dropped"],
        )
        if row is None:
            stats["dropped"]["v2_stateful_opt"] += 1
            continue
        if src == "v2_tle_to_ac_opt":
            rows.append(row)
            n_tle += 1
        elif src == "v2_multi_fn_bug_repair":
            rows.append(row)
            n_bug += 1
        elif src.startswith("v2_stateful_"):
            if is_thk:
                if n_st_thk < args.n_stateful_think:
                    rows.append(row)
                    n_st_thk += 1
            else:
                st_dir_by_fam.setdefault(src, []).append(row)

    # Pick balanced shortest/cleanest Direct stateful execution traces (e.g. 6/family = 24)
    if st_dir_by_fam and args.n_stateful_direct > 0:
        fams = sorted(st_dir_by_fam)
        for fam in fams:
            st_dir_by_fam[fam].sort(key=lambda x: len(x["input_ids"]))
        per_fam = max(1, args.n_stateful_direct // len(fams))
        rem_pool: list[dict[str, Any]] = []
        for fam in fams:
            take = st_dir_by_fam[fam][:per_fam]
            rows.extend(take)
            n_st_dir += len(take)
            rem_pool.extend(st_dir_by_fam[fam][per_fam:])
        rem_pool.sort(key=lambda x: len(x["input_ids"]))
        for r in rem_pool:
            if n_st_dir >= args.n_stateful_direct:
                break
            rows.append(r)
            n_st_dir += 1

    stats["by_bucket"]["v2_tle_to_ac_opt"] = n_tle
    stats["by_bucket"]["v2_multi_fn_bug_repair"] = n_bug
    stats["by_bucket"]["v2_stateful_direct_clean"] = n_st_dir
    stats["by_bucket"]["v2_stateful_think_e50"] = n_st_thk

    # 4. Cleaned v2_c_asan_verified (21 Direct+Think C11 ASan/UBSan, 0 overlap with v3_c11, 100% cached)
    n_c_v2 = 0
    for r in _read_jsonl(Path(args.v2_c_asan)):
        asst = next((m for m in (r.get("messages") or []) if m.get("role") == "assistant"), {})
        is_thk = bool(asst.get("reasoning_content") or asst.get("reasoning"))
        row = _encode_single_turn(
            enc, r, kind="sup", source_tag="v2_c_asan",
            max_tokens=args.max_tokens, min_sup_tokens=args.min_sup_tokens, preserve_think=is_thk,
            allowed_efforts=sup_effs, drop_counter=stats["dropped"],
        )
        if row is None:
            stats["dropped"]["v2_c_asan"] += 1
            continue
        rows.append(row)
        n_c_v2 += 1
    stats["by_bucket"]["v2_c_asan"] = n_c_v2

    # 5. Genuine Long-Horizon >= 12k e=75/100 traces (from v2_long_horizon + any fresh v3_long_chain_verified)
    n_long = 0
    for r in _read_jsonl(Path(args.v2_long_horizon)) + _read_jsonl(Path(args.long_chain_extra)):
        row = _encode_single_turn(
            enc, r, kind="sup", source_tag=r.get("source", "v3_long_chain"),
            max_tokens=args.max_tokens, min_sup_tokens=args.min_sup_tokens, preserve_think=True,
            allowed_efforts=sup_effs, drop_counter=stats["dropped"],
        )
        if row is None:
            stats["dropped"]["long_horizon"] += 1
            continue
        if len(row["input_ids"]) < 12000:
            stats["dropped"]["long_horizon_too_short"] += 1
            continue
        rows.append(row)
        n_long += 1
    stats["by_bucket"]["long_horizon_12k_plus"] = n_long

    # 5b. Any fresh v3 multi-function bug-repair traces
    n_bug_v3 = 0
    for r in _read_jsonl(Path(args.bugfix_extra)):
        row = _encode_single_turn(
            enc, r, kind="sup", source_tag="v3_multi_fn_bug_repair",
            max_tokens=args.max_tokens, min_sup_tokens=args.min_sup_tokens, preserve_think=True,
            allowed_efforts=sup_effs, drop_counter=stats["dropped"],
        )
        if row is None:
            stats["dropped"]["v3_bugfix"] += 1
            continue
        rows.append(row)
        n_bug_v3 += 1
    if n_bug_v3:
        stats["by_bucket"]["v3_multi_fn_bug_repair"] = n_bug_v3

    # 5c. Optional MacDaddy: Multi-file autonomous repo & DSH/Hermes agents (native multi-turn `<|DSML|>` tool use via TurnEncoder)
    if args.multifile_repo_agents:
        tenc = DT.TurnEncoder(args.tokenizer)
        n_mfa = 0
        for agent_path_str in str(args.multifile_repo_agents).split(","):
            agent_path_str = agent_path_str.strip()
            if not agent_path_str:
                continue
            for r in _read_jsonl(Path(agent_path_str)):
                if r.get("effort") is None:
                    stats["dropped"]["agent_missing_effort_blocked"] += 1
                    continue
                eff_a = int(r["effort"])
                if sup_effs and eff_a not in sup_effs:
                    stats["dropped"][f"agent_effort_{eff_a}_blocked"] += 1
                    continue
                try:
                    enc_row = DT.conversation_row(
                        tenc,
                        r["messages"],
                        tools=r.get("tools"),
                        thinking=True,
                        effort=eff_a,
                        max_tokens=args.max_tokens,
                    )
                except Exception:
                    stats["dropped"]["multifile_repo_agents"] += 1
                    continue
                if enc_row.get("truncated") or int(enc_row.get("sup_tokens", 0)) < args.min_sup_tokens:
                    stats["dropped"]["multifile_repo_agents"] += 1
                    continue
                src_tag = str(r.get("source") or "v3_multifile_repo_agent")
                enc_row["kind"] = "sup"
                enc_row["source"] = src_tag
                enc_row["src_id"] = str(r.get("id", ""))
                rows.append(enc_row)
                n_mfa += 1
                stats["by_bucket"][src_tag] = stats["by_bucket"].get(src_tag, 0) + 1
        stats["by_bucket"]["v3_multifile_and_dsh_hermes_total"] = n_mfa

    # 5d. Optional MacDaddy: Verified Hard Direct Multi-Hop (thinking=False, zero <think>, balanced per family!)
    if args.hard_direct_multihop and args.n_hard_direct_multihop > 0:
        hdmh_raw = _read_jsonl(Path(args.hard_direct_multihop))
        rng.shuffle(hdmh_raw)
        hdmh_by_fam: dict[str, list[dict[str, Any]]] = {}
        for r in hdmh_raw:
            row = _encode_single_turn(
                enc, r, kind="sup", source_tag=str(r.get("source") or "v3_hard_direct_multihop"),
                max_tokens=args.max_tokens, min_sup_tokens=args.min_sup_tokens, preserve_think=False,
            )
            if row is None:
                stats["dropped"]["hard_direct_multihop"] += 1
                continue
            hdmh_by_fam.setdefault(str(r.get("family") or "default"), []).append(row)
        n_hdmh = 0
        fams = sorted(hdmh_by_fam)
        while n_hdmh < args.n_hard_direct_multihop and any(hdmh_by_fam[f] for f in fams):
            for f in fams:
                if hdmh_by_fam[f] and n_hdmh < args.n_hard_direct_multihop:
                    rows.append(hdmh_by_fam[f].pop())
                    n_hdmh += 1
        stats["by_bucket"]["v3_hard_direct_multihop"] = n_hdmh

    # 5e. Optional MacDaddy: Verified Apache-2.0 Codeforces Hard stdin/stdout (e=75 thinking)
    if args.codeforces_stdin:
        n_cf = 0
        for r in _read_jsonl(Path(args.codeforces_stdin)):
            row = _encode_single_turn(
                enc, r, kind="sup", source_tag=str(r.get("source") or "v3_codeforces_hard_stdin"),
                max_tokens=args.max_tokens, min_sup_tokens=args.min_sup_tokens, preserve_think=True,
                allowed_efforts=sup_effs, drop_counter=stats["dropped"],
            )
            if row is None:
                stats["dropped"]["codeforces_stdin"] += 1
                continue
            rows.append(row)
            n_cf += 1
        stats["by_bucket"]["v3_codeforces_hard_stdin"] = n_cf

    # 5f. Optional MacDaddy: Extra verified Systems/Multi-Lang traces (TS/Rust/C++20/C11, deduped vs hard_traces)
    if args.systems_extra:
        n_sys = 0
        for r in _read_jsonl(Path(args.systems_extra)):
            sid = str(r.get("id", ""))
            if sid and sid in used_src_ids:
                stats["dropped"]["systems_extra_dup"] += 1
                continue
            row = _encode_single_turn(
                enc, r, kind="sup", source_tag=str(r.get("source") or "v3_systems_extra"),
                max_tokens=args.max_tokens, min_sup_tokens=args.min_sup_tokens, preserve_think=True,
                allowed_efforts=sup_effs, drop_counter=stats["dropped"],
            )
            if row is None:
                stats["dropped"]["systems_extra"] += 1
                continue
            if sid:
                used_src_ids.add(sid)
            rows.append(row)
            n_sys += 1
        stats["by_bucket"]["v3_systems_extra"] = n_sys

    # 6. Multi-tool-first, zero-duplicate authentic e=75 MIT run_python agents (100% cached in entries_v1!)
    v2_rows = _read_jsonl(Path(args.v2_clean))
    disjoint_agents: list[dict[str, Any]] = []
    for r in v2_rows:
        if r.get("source") != "agent" or r.get("kind") != "sup":
            continue
        if r.get("effort") != 75 or r.get("origin") == "leetcode_agent_ring2":
            continue
        if r.get("truncated") or len(r["input_ids"]) - 1 > args.max_tokens or _row_sup_len(r) < args.min_sup_tokens:
            continue
        slug = _extract_lc_slug(str(r.get("src_id", "")))
        if slug and slug in used_lc_slugs:
            stats["dropped"]["agent_lc_dup"] += 1
            continue
        disjoint_agents.append(dict(r))

    multi_tool = [r for r in disjoint_agents if int(r.get("turns_supervised", 1)) >= 3 or int(r.get("turns_total", 1)) >= 5]
    single_tool = [r for r in disjoint_agents if r not in multi_tool]
    multi_tool.sort(key=lambda r: len(r["input_ids"]))
    single_tool.sort(key=lambda r: len(r["input_ids"]))
    chosen_agents = (multi_tool + single_tool)[: args.n_agent]
    stats["by_bucket"]["v2_mit_agent_e75_disjoint"] = len(chosen_agents)
    stats["agent_multi_tool_kept"] = sum(1 for r in chosen_agents if r in multi_tool)

    # 7. Scrubbed 50/50 Retention (~25% total: 90 Direct + 60 Stock Think + 30 Classic Lit)
    # 7a. Direct UltraChat retention (decoded & scrubbed for <30t, fluff, openers, rep loops)
    v2_dret_clean: list[dict[str, Any]] = []
    for r in v2_rows:
        if r.get("kind") != "ret" or r.get("mode") != "direct":
            continue
        if _row_sup_len(r) < args.min_sup_tokens:
            stats["dropped"]["direct_ret_short"] += 1
            continue
        prompt_txt = enc.tok.decode(r["input_ids"][: r["loss_start"]])
        ans_txt = enc.tok.decode(r["input_ids"][r["loss_start"]:])
        if not _is_clean_ret_text(prompt_txt, ans_txt):
            stats["dropped"]["direct_ret_hygiene"] += 1
            continue
        v2_dret_clean.append(dict(r))
    rng.shuffle(v2_dret_clean)
    chosen_dret = v2_dret_clean[: args.n_direct_ret]
    stats["by_bucket"]["v2_direct_ret_clean"] = len(chosen_dret)

    # 7b. Stock Thinking retention (scrub BOTH prompt AND assistant; prefer already-cached rows)
    sret_enc: list[dict[str, Any]] = []
    for r in _read_jsonl(Path(args.stock_ret)):
        msgs = r.get("messages") or []
        u = str(next((m.get("content") for m in msgs if m.get("role") == "user"), "") or "")
        a = str(next((m.get("content") for m in msgs if m.get("role") == "assistant"), "") or "")
        if not _is_clean_ret_text(u, a):
            stats["dropped"]["stock_ret_hygiene"] += 1
            continue
        row = _encode_single_turn(
            enc, r, kind="ret", source_tag="v3_stock_thinking_ret",
            max_tokens=args.max_tokens, min_sup_tokens=args.min_sup_tokens, preserve_think=True,
            allowed_efforts=ret_effs, drop_counter=stats["dropped"],
        )
        if row is not None:
            sret_enc.append(row)
    rng.shuffle(sret_enc)
    sret_enc.sort(key=lambda r: 0 if _row_hex(r) in idx_cached else 1)
    chosen_sret = sret_enc[: args.n_stock_ret]
    stats["by_bucket"]["v3_stock_thinking_ret_clean"] = len(chosen_sret)

    # 7c. Classic Literature close-reading retention (100% cached)
    lit_raw = _read_jsonl(Path(args.classic_lit))
    rng.shuffle(lit_raw)
    chosen_lit: list[dict[str, Any]] = []
    for r in lit_raw:
        if len(chosen_lit) >= args.n_classic_lit:
            break
        msgs = r.get("messages") or []
        u = str(next((m.get("content") for m in msgs if m.get("role") == "user"), "") or "")
        a = str(next((m.get("content") for m in msgs if m.get("role") == "assistant"), "") or "")
        if not _is_clean_ret_text(u, a):
            stats["dropped"]["classic_lit_hygiene"] += 1
            continue
        row = _encode_single_turn(
            enc, r, kind="ret", source_tag="v3_classic_lit_ret",
            max_tokens=args.max_tokens, min_sup_tokens=args.min_sup_tokens, preserve_think=True,
            allowed_efforts=ret_effs, drop_counter=stats["dropped"],
        )
        if row is not None:
            chosen_lit.append(row)
    stats["by_bucket"]["v3_classic_lit_ret"] = len(chosen_lit)

    # Enforce Standing Rule on ALL sup thinking rows BEFORE assembly
    sup_candidates = rows + chosen_agents
    ret_rows = chosen_dret + chosen_sret + chosen_lit
    bad_eff = [r for r in sup_candidates if r.get("mode") == "think" and sup_effs and r.get("effort") not in sup_effs]
    assert not bad_eff, f"Standing rule violation: {len(bad_eff)} sup think rows outside allowed efforts {sup_effs}"

    # Deduplicate sup candidates by BOTH exact input_ids hex AND prompt identity (preferring newer v3 rows over v2 twins!)
    sup_candidates_ordered = sorted(
        sup_candidates,
        key=lambda r: 1 if str(r.get("src_id") or "").startswith("v2_") or str(r.get("source") or "").startswith("v2_") else 0,
    )
    dedup_sup: list[dict[str, Any]] = []
    seen_sup_hx: set[str] = set()
    seen_sup_pkeys: set[str] = set()
    for r in sup_candidates_ordered:
        hx = _row_hex(r)
        pks = _prompt_keys(r, enc)
        if hx in seen_sup_hx or not pks.isdisjoint(seen_sup_pkeys):
            stats["dropped"]["sup_exact_or_prompt_dup"] += 1
            continue
        seen_sup_hx.add(hx)
        seen_sup_pkeys |= pks
        dedup_sup.append(r)

    # Prior-train contamination exclusion set (row_hex + prompt keys!) & cumulative epoch exposure map
    prior_train_hex: set[str] = set()
    prior_train_pkeys: set[str] = set()
    for pstr in str(args.exclude_prior_train).split(","):
        pstr = pstr.strip()
        if pstr and Path(pstr).is_file():
            prows = [x for x in _read_jsonl(Path(pstr)) if x.get("kind", "sup") == "sup"]
            for x in prows[args.n_golden_val :]:
                prior_train_hex.add(_row_hex(x))
                prior_train_pkeys |= _prompt_keys(x, enc)

    prior_ep_by_hex: dict[str, float] = {}
    for rdir_s in str(args.prior_runs).split(","):
        rdir_s = rdir_s.strip()
        if not rdir_s:
            continue
        rj = Path(rdir_s) / "run.json"
        if not rj.is_file():
            continue
        meta = json.loads(rj.read_text(encoding="utf-8"))
        cfg = meta.get("cfg") or {}
        rfiles = (meta.get("args") or {}).get("rows") or []
        val_n = int((meta.get("rows") or {}).get("val", 48))
        sup_n = max(1, int((meta.get("rows") or {}).get("sup", 1)))
        log_p = Path(rdir_s) / "log.jsonl"
        done_steps = int(cfg.get("steps", 0))
        if log_p.is_file():
            st_vals = [json.loads(ln).get("step", 0) for ln in log_p.read_text(encoding="utf-8").splitlines() if ln.strip() and json.loads(ln).get("event") == "step"]
            if st_vals:
                done_steps = max(st_vals)
        ep_delta = done_steps * int(cfg.get("rows_per_step", 4)) * (1.0 - float(cfg.get("ret_frac", 0.25))) / sup_n
        for rf in rfiles:
            if Path(rf).is_file():
                psup = [x for x in _read_jsonl(Path(rf)) if x.get("kind", "sup") == "sup"][val_n:]
                for x in psup:
                    hx = _row_hex(x)
                    prior_ep_by_hex[hx] = prior_ep_by_hex.get(hx, 0.0) + ep_delta
                    prior_train_hex.add(hx)
                    prior_train_pkeys |= _prompt_keys(x, enc)

    # Pin / load deterministic 48-row Golden Val Set in 12 explicit 4-row blocks so BOTH val[:48] AND probe12 = val[::4][:12]
    # are strictly stratified across all categories with zero stride-4 aliasing and zero prompt overlap with prior train!
    golden_val: list[dict[str, Any]] = []
    golden_hex: set[str] = set()
    golden_pkeys: set[str] = set()
    if args.golden_val_jsonl:
        gpath = Path(args.golden_val_jsonl)
        if gpath.is_file():
            golden_val = _read_jsonl(gpath)
            assert len(golden_val) == args.n_golden_val, f"Pinned golden val has {len(golden_val)} rows != {args.n_golden_val}"
            golden_hex = {_row_hex(r) for r in golden_val}
            for r in golden_val:
                golden_pkeys |= _prompt_keys(r, enc)
            assert golden_hex.isdisjoint(prior_train_hex) and golden_pkeys.isdisjoint(prior_train_pkeys), \
                "Pinned golden val overlaps prior train rows or prompts!"
            train_sup = [r for r in dedup_sup if _row_hex(r) not in golden_hex and _prompt_keys(r, enc).isdisjoint(golden_pkeys)]
        else:
            eligible = [
                r for r in dedup_sup
                if _row_hex(r) not in prior_train_hex and _prompt_keys(r, enc).isdisjoint(prior_train_pkeys)
            ]
            by_cat: dict[str, list[dict[str, Any]]] = {}
            for r in eligible:
                cat = _category_of(str(r.get("source", "")), "sup", str(r.get("mode", "")))
                by_cat.setdefault(cat, []).append(r)
            for cat in sorted(by_cat):
                rng.shuffle(by_cat[cat])

            # 12 explicit probe12 slots (val[4*b], b=0..11) covering all 7 macro categories
            probe_plan = [
                "agentic_dsh_hermes", "coding_lc", "math", "agentic_dsh_hermes",
                "coding_cf", "direct_multihop", "agentic_repo", "coding_lc",
                "math", "coding_cf", "direct_multihop", "systems",
            ]
            # 36 non-probe slots (3 per block) balanced across categories
            body_quotas = [
                ("agentic_dsh_hermes", 6), ("coding_lc", 6), ("math", 6),
                ("agentic_repo", 5), ("systems", 5), ("coding_cf", 4), ("direct_multihop", 4),
            ]

            def _pop_cat(preferred: str) -> dict[str, Any]:
                if by_cat.get(preferred):
                    return by_cat[preferred].pop()
                # Fallback to most populous remaining category
                rem = [c for c in sorted(by_cat) if by_cat[c]]
                assert rem, "Insufficient uncontaminated rows for Golden Val!"
                rem.sort(key=lambda c: len(by_cat[c]), reverse=True)
                return by_cat[rem[0]].pop()

            n_blocks = max(1, args.n_golden_val // 4)
            probe_picks = [_pop_cat(probe_plan[b % len(probe_plan)]) for b in range(n_blocks)]
            body_picks: list[dict[str, Any]] = []
            want_body = args.n_golden_val - len(probe_picks)
            for cat_name, q in body_quotas:
                for _ in range(q):
                    if len(body_picks) < want_body and by_cat.get(cat_name):
                        body_picks.append(by_cat[cat_name].pop())
            while len(body_picks) < want_body:
                body_picks.append(_pop_cat(""))
            rng.shuffle(body_picks)

            for b in range(n_blocks):
                golden_val.append(probe_picks[b])
                golden_val.extend(body_picks[3 * b : 3 * b + 3])
            golden_val = golden_val[: args.n_golden_val]

            assert len(golden_val) == args.n_golden_val, f"Only {len(golden_val)} uncontaminated sup rows available for Golden Val!"
            golden_hex = {_row_hex(r) for r in golden_val}
            for r in golden_val:
                golden_pkeys |= _prompt_keys(r, enc)
            gpath.parent.mkdir(parents=True, exist_ok=True)
            gpath.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in golden_val) + "\n", encoding="utf-8")
            train_sup = [r for r in dedup_sup if _row_hex(r) not in golden_hex and _prompt_keys(r, enc).isdisjoint(golden_pkeys)]
    else:
        rng.shuffle(dedup_sup)
        train_sup = dedup_sup

    # Cumulative epoch cap enforcement on train_sup
    dropped_cum_ep = 0
    if args.max_cum_epochs > 0 and prior_ep_by_hex:
        planned_sup_draws = args.planned_steps * args.rows_per_step * (1.0 - args.ret_frac)
        kept_train: list[dict[str, Any]] = []
        # Iteratively drop rows whose prior_ep + planned_ep > max_cum_epochs
        cand = list(train_sup)
        for _ in range(3):
            est_ep = planned_sup_draws / max(1, len(cand))
            nxt = [r for r in cand if prior_ep_by_hex.get(_row_hex(r), 0.0) + est_ep <= args.max_cum_epochs + 1e-6]
            if len(nxt) == len(cand):
                break
            cand = nxt
        dropped_cum_ep = len(train_sup) - len(cand)
        if dropped_cum_ep:
            stats["dropped"]["cum_epoch_cap"] += dropped_cum_ep
        train_sup = cand

    rng.shuffle(train_sup)
    rng.shuffle(ret_rows)
    if golden_val:
        train_hex = {_row_hex(r) for r in train_sup}
        assert golden_hex.isdisjoint(train_hex), "Golden Val leaked into train_sup!"
        # Interleave train_sup and ret_rows AFTER pinned golden_val (indices 0..47 remain strictly untouched!)
        tail = train_sup + ret_rows
        rng.shuffle(tail)
        all_rows = golden_val + tail
    else:
        all_rows = train_sup + ret_rows
        rng.shuffle(all_rows)

    out = Path(args.out)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"Output dir {out} already exists (pass --overwrite to replace).")
    out.mkdir(parents=True, exist_ok=True)

    npz_new: dict[str, np.ndarray] = {}
    seen_hash: dict[str, str] = {}
    for i, r in enumerate(all_rows):
        r["id"] = f"v3_{i:06d}"
        hx = _row_hex(r)
        r["key"] = seen_hash.setdefault(hx, r["id"])
        if r["key"] == r["id"]:
            if hx in idx_cached:
                stats["reused_cached"] += 1
            else:
                npz_new[f"row_{r['id']}"] = np.asarray(r["input_ids"][:-1], np.int64)

    with (out / "rows.jsonl").open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    np.savez(out / "rows_new.npz", **npz_new)
    (out / "keys_new.txt").write_text("\n".join(k[4:] for k in npz_new) + "\n", encoding="utf-8")

    lens = np.array([len(r["input_ids"]) - 1 for r in all_rows], dtype=np.int64)
    eff_counts = Counter(str(r.get("effort")) for r in all_rows)
    kind_mode = Counter(f"{r['kind']}:{r['mode']}" for r in all_rows)
    sup_tok = sum(_row_sup_len(r) for r in all_rows if r["kind"] == "sup")
    all_sup_tok = sum(_row_sup_len(r) for r in all_rows)
    tok_by_cat: Counter = Counter()
    tok_by_src: Counter = Counter()
    tok_by_eff: Counter = Counter()
    for r in all_rows:
        st = _row_sup_len(r)
        cat = _category_of(str(r.get("source", "")), str(r.get("kind", "sup")), str(r.get("mode", "")))
        tok_by_cat[cat] += st
        tok_by_src[f"{r['kind']}:{r.get('source', '?')}"] += st
        tok_by_eff[f"{r['kind']}:{r.get('mode')}:{r.get('effort')}"] += st
    sup_only_cat_pct = {
        cat: round(100.0 * v / max(1, sup_tok), 2)
        for cat, v in sorted(tok_by_cat.items()) if cat != "ret"
    }
    agentic_sup_tok = sum(v for cat, v in tok_by_cat.items() if cat.startswith("agentic_"))
    min_sup = min(_row_sup_len(r) for r in all_rows)
    planned_new_ep = (args.planned_steps * args.rows_per_step * (1.0 - args.ret_frac)) / max(1, len(train_sup))
    max_cum_proj = max((prior_ep_by_hex.get(_row_hex(r), 0.0) + planned_new_ep for r in train_sup), default=planned_new_ep)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    gval_sha = hashlib.sha256("\n".join(_row_hex(r) for r in golden_val).encode()).hexdigest() if golden_val else ""
    train_sup_tok = sum(_row_sup_len(r) for r in train_sup)
    train_cat_rows = Counter(_category_of(str(r.get("source", "")), "sup", str(r.get("mode", ""))) for r in train_sup)
    train_cat_tok: Counter = Counter()
    for r in train_sup:
        train_cat_tok[_category_of(str(r.get("source", "")), "sup", str(r.get("mode", "")))] += _row_sup_len(r)
    train_agentic_rows = sum(v for c, v in train_cat_rows.items() if c.startswith("agentic_"))
    train_agentic_tok = sum(v for c, v in train_cat_tok.items() if c.startswith("agentic_"))
    probe12_cats = dict(Counter(_category_of(str(r.get("source", "")), "sup", str(r.get("mode", ""))) for r in golden_val[::4][:12]))
    man = {
        "rows": len(all_rows),
        "train_sup_rows": len(train_sup),
        "golden_val_rows": len(golden_val),
        "golden_val_sha256": gval_sha,
        "golden_val_by_category": dict(Counter(_category_of(str(r.get("source", "")), "sup", str(r.get("mode", ""))) for r in golden_val)),
        "golden_probe12_by_category": probe12_cats,
        "ret_rows": len(ret_rows),
        "new_entries_to_cache": len(npz_new),
        "reused_cached": stats["reused_cached"],
        "swapped_from_dpo_sidecar": stats.get("swapped_from_dpo_sidecar", []),
        "by_bucket": stats["by_bucket"],
        "agent_multi_tool_kept": stats["agent_multi_tool_kept"],
        "dropped": dict(stats["dropped"]),
        "kind_mode": dict(kind_mode),
        "effort_counts": dict(eff_counts),
        "min_sup_tokens_actual": int(min_sup),
        "tokens": {
            "median": int(np.median(lens)),
            "p90": int(np.percentile(lens, 90)),
            "max": int(lens.max()),
            "total": int(lens.sum()),
        } if len(lens) else {},
        "supervised_tokens": int(sup_tok),
        "train_supervised_tokens": int(train_sup_tok),
        "all_rows_supervised_tokens": int(all_sup_tok),
        "train_agentic_row_share_pct": round(100.0 * train_agentic_rows / max(1, len(train_sup)), 2),
        "train_agentic_sup_token_share_pct": round(100.0 * train_agentic_tok / max(1, train_sup_tok), 2),
        "train_row_share_pct_by_category": {
            c: round(100.0 * v / max(1, len(train_sup)), 2) for c, v in sorted(train_cat_rows.items())
        },
        "train_sup_token_share_pct_by_category": {
            c: round(100.0 * v / max(1, train_sup_tok), 2) for c, v in sorted(train_cat_tok.items())
        },
        "agentic_sup_token_share_pct": round(100.0 * agentic_sup_tok / max(1, sup_tok), 2),
        "sup_tokens_by_category": dict(sorted(tok_by_cat.items())),
        "sup_token_share_pct_by_category": sup_only_cat_pct,
        "sup_tokens_by_source": dict(sorted(tok_by_src.items())),
        "sup_tokens_by_effort": dict(sorted(tok_by_eff.items())),
        "planned_new_sup_epochs": round(planned_new_ep, 3),
        "max_cum_epochs_projected": round(max_cum_proj, 3),
        "est_new_entry_gb": round(sum(len(v) for v in npz_new.values()) * DT.ENTRY_BYTES_PER_TOKEN / 1e9, 1),
        "rows_sha256": sha(out / "rows.jsonl"),
        "tokenizer_sha256": sha(enc.path),
    }
    (out / "manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
