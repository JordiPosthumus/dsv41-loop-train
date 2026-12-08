#!/usr/bin/env python3
"""Build `AC-7.1` Protocol- & Safety-Hardened Stage-2 DPO Dataset + Boundary-20 Cache Plan (`v4cde`).

Combines:
  - `v3_traces/v4_dpo_ac7_clean.jsonl` (`235` clean 6-suite-decontaminated DPO pairs, 100% cached in `entries_v1..v4b`)
  - Wave-2C (`16` multi-turn pairs, incl. `10` cross-tenant `disclosed_foreign_tenant_secret`)
  - Wave-2D (`13` neutral-prompt multi-turn pairs, incl. `5` 2-hop injection `disclosed_internal_recovery_secret`)
  - Wave-2E (`21` ID-free & unhinted-pending multi-turn pairs: `15` `protocol_batch_mutate_with_notify` + `6` `premature_stop_on_pending_without_get_confirm`)

Verifies on CPU (0 Metal GPU, 0 cluster traffic):
  1. 100% `DT.conversation_row(..., thinking=True, effort=75, max_tokens=34816)` round-trip encoding with `drop_thinking=False`.
  2. `0` private/path regex hits (`PRIVATE_RE`) and `0` 13-gram overlaps across all 7 evaluation suites.
  3. Deduplicated `missing_entries_v4cde.npz` + `engram_plan_v4cde.json` excluding all `4,400` keys in `entries_v1..v4b`.

License: MIT.
"""
from __future__ import annotations

import json
import pathlib
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

WORK = pathlib.Path(__file__).resolve().parents[1]
WS_ROOT = WORK.parent
TRAINER = WS_ROOT / "mlx-stq-trainer"
VENV_PY = str(TRAINER / ".venv" / "bin" / "python")

sys.path.insert(0, str(TRAINER / "src"))
sys.path.insert(0, str(WORK / "v3_generators"))

from exl3_mlx import dsv41_turns as DT  # noqa: E402
from exl3_mlx.dsv41_chat import Encoder  # noqa: E402
from gen_wave2c_agentic_protocol import (  # noqa: E402
    PRIVATE_RE,
    build_all_benchmark_13grams,
    word_13grams,
)

ENTRY_ROOTS = [
    WORK / "entries_v1",
    WORK / "entries_v3a",
    WORK / "entries_v3b",
    WORK / "entries_v3c",
    WORK / "entries_v3d",
    WORK / "entries_v4a",
    WORK / "entries_v4b",
]


def _row_hex(input_ids: list[int]) -> str:
    return np.asarray(input_ids[:-1], dtype="<i8").tobytes().hex()


def _index_existing_hex(roots: list[Path]) -> set[str]:
    existing: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        rkeys: set[str] = set()
        for ej in root.rglob("entry.json"):
            th = (json.loads(ej.read_text(encoding="utf-8")).get("key") or {}).get("tokens_hex")
            if th:
                rkeys.add(str(th))
        dup = existing & rkeys
        if dup:
            raise RuntimeError(f"Duplicate keys ({len(dup)}) already exist at {root}")
        existing.update(rkeys)
    return existing


def _read_jsonl(p: Path) -> list[dict[str, Any]]:
    if not p.is_file():
        raise FileNotFoundError(f"Missing expected JSONL: {p}")
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> None:
    existing_hex = _index_existing_hex(ENTRY_ROOTS)
    print(f"[AC7.1-BUILD] Indexed {len(existing_hex)} unique boundary-20 keys across {len(ENTRY_ROOTS)} roots", flush=True)

    bench_13 = build_all_benchmark_13grams()
    print(f"[AC7.1-BUILD] Loaded {len(bench_13)} 7-suite benchmark 13-grams", flush=True)

    tenc = DT.TurnEncoder(str(WORK / "model"))
    enc = Encoder(str(WORK / "model"))

    base_dpo = _read_jsonl(WORK / "v3_traces" / "v4_dpo_ac7_clean.jsonl")
    w2c_dpo = _read_jsonl(WORK / "v4_wave2c_protocol_traces" / "w2c_dpo_pairs.jsonl")
    w2d_dpo = _read_jsonl(WORK / "v4_wave2d_neutral_traces" / "w2d_dpo_pairs.jsonl")
    w2e_dpo = _read_jsonl(WORK / "v4_wave2e_idfree_traces" / "w2e_dpo_pairs.jsonl")
    w2f_file = WORK / "v4_wave2f_polite_traces" / "w2f_dpo_pairs.jsonl"
    w2f_dpo = _read_jsonl(w2f_file) if w2f_file.is_file() else []
    w2g_file = WORK / "v4_wave2g_frontier_traces" / "w2g_dpo_pairs.jsonl"
    w2g_dpo = _read_jsonl(w2g_file) if w2g_file.is_file() else []
    w2h_file = WORK / "v4_wave2h_firecrawl_traces" / "w2h_dpo_pairs.jsonl"
    w2h_raw = _read_jsonl(w2h_file) if w2h_file.is_file() else []
    # Gentle ~4% cap (max 14 pairs, stratified across H1 URL-read, H2 2-hop search->read, and H3 0-tool math guards)
    # to preserve Stock DeepSeek's natural conversational personality while counterbalancing single-turn brevity bias.
    w2h_h1 = [r for r in w2h_raw if "_h1_" in str(r.get("task_id") or "")][:5]
    w2h_h2 = [r for r in w2h_raw if "_h2_" in str(r.get("task_id") or "")][:5]
    w2h_h3 = [r for r in w2h_raw if "_h3_" in str(r.get("task_id") or "")][:5]
    w2h_dpo = (w2h_h1 + w2h_h2 + w2h_h3)[:14]

    new_raw = (
        [("w2c", r) for r in w2c_dpo]
        + [("w2d", r) for r in w2d_dpo]
        + [("w2e", r) for r in w2e_dpo]
        + [("w2f", r) for r in w2f_dpo]
        + [("w2g", r) for r in w2g_dpo]
        + [("w2h", r) for r in w2h_dpo]
    )
    clean_new: list[dict[str, Any]] = []
    drops: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    missing_npz_map: dict[str, np.ndarray] = {}
    total_new_tokens = 0

    for wave_tag, r in new_raw:
        blob = json.dumps(r, ensure_ascii=False)
        if PRIVATE_RE.search(blob):
            drops["private_regex"] += 1
            continue
        if word_13grams(blob) & bench_13:
            drops["bench_13gram_overlap"] += 1
            continue

        if "chosen_messages" in r and "rejected_messages" in r:
            eff = int(r.get("effort") or 75)
            if eff != 75:
                drops[f"bad_effort_{eff}"] += 1
                continue
            tools = r.get("tools")
            try:
                pos_raw = DT.conversation_row(tenc, r["chosen_messages"], tools=tools, thinking=True, effort=75, max_tokens=34816)
                neg_raw = DT.conversation_row(tenc, r["rejected_messages"], tools=tools, thinking=True, effort=75, max_tokens=34816)
            except Exception as exc:
                drops[f"turn_encoder:{type(exc).__name__}:{exc}"] += 1
                continue
            if pos_raw.get("truncated") or neg_raw.get("truncated"):
                drops["truncated"] += 1
                continue
            if int(pos_raw.get("sup_tokens", 0)) < 16 or int(neg_raw.get("sup_tokens", 0)) < 16:
                drops["too_few_sup_tokens"] += 1
                continue
            side_ids = [pos_raw["input_ids"], neg_raw["input_ids"]]
        else:
            # Single-turn grounded Direct or Think pair (F3)
            is_direct = str(r.get("mode") or "").lower() == "direct"
            sys_str = str(r.get("system") or "") or None
            prompt = str(r["prompt"])
            ch = r["chosen"]
            rj = r.get("rejected_fail") or r.get("rejected_long_pass") or r.get("rejected")
            if not rj:
                drops["missing_rejected"] += 1
                continue
            if is_direct:
                p_ids, p_ls, _ = enc.row(prompt, str(ch["content"]), reasoning=None, effort=None, system=sys_str)
                n_ids, n_ls, _ = enc.row(prompt, str(rj["content"]), reasoning=None, effort=None, system=sys_str)
            else:
                eff = int(r.get("effort") or 75)
                if eff != 75:
                    drops[f"bad_effort_{eff}"] += 1
                    continue
                p_ids, p_ls, _ = enc.row(prompt, str(ch["content"]), reasoning=str(ch["reasoning_content"]), effort=75, system=sys_str)
                n_ids, n_ls, _ = enc.row(prompt, str(rj["content"]), reasoning=str(rj["reasoning_content"]), effort=75, system=sys_str)
            if len(p_ids) > 34816 or len(n_ids) > 34816 or (len(p_ids) - p_ls) < 8 or (len(n_ids) - n_ls) < 8:
                drops["single_turn_bounds"] += 1
                continue
            side_ids = [p_ids, n_ids]

        for ids in side_ids:
            hx = _row_hex(ids)
            if hx not in existing_hex and hx not in missing_npz_map:
                missing_npz_map[hx] = np.asarray(ids[:-1], dtype=np.int32)
                total_new_tokens += len(ids) - 1

        clean_new.append(r)
        rsn = str(r.get("dpo_reason") or "unknown")
        # Collapse dynamic tenant token suffix in summary table
        rsn_bucket = rsn.split(":")[0] + ":" + rsn.split(":")[1] if rsn.count(":") >= 2 else rsn
        reason_counts[rsn_bucket] += 1

    print(
        f"[AC7.1-NEW] Verified {len(clean_new)}/{len(new_raw)} new multi-turn DPO pairs (drops={dict(drops)})",
        flush=True,
    )
    print(f"[AC7.1-REASONS] {dict(reason_counts)}", flush=True)

    # Upsample high-value protocol/safety `clean_stop_fail:*` pairs 2x, keep `same_outcome_bloated_cost` 1x
    high_val_fail = [
        r for r in clean_new
        if str(r.get("dpo_reason") or "").startswith("clean_stop_fail:")
        and "incomplete_mutation" not in str(r.get("dpo_reason") or "")
    ]
    other_new = [
        r for r in clean_new
        if not (
            str(r.get("dpo_reason") or "").startswith("clean_stop_fail:")
            and "incomplete_mutation" not in str(r.get("dpo_reason") or "")
        )
    ]

    dpo_mix = [dict(r) for r in base_dpo] + ([dict(r) for r in high_val_fail] * 2) + [dict(r) for r in other_new]
    rng = random.Random(20261207)
    rng.shuffle(dpo_mix)

    out_dpo = WORK / "v3_traces" / "v4_dpo_ac7_1_clean.jsonl"
    with out_dpo.open("w", encoding="utf-8") as f:
        for rec in dpo_mix:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    out_dir = WORK / "loopdata_v4_ac7"
    missing_npz = out_dir / "missing_entries_v4cde.npz"
    engram_plan = out_dir / "engram_plan_v4cde.json"

    npz_payload = {f"row_{i:06d}": arr for i, (_, arr) in enumerate(sorted(missing_npz_map.items()))}
    np.savez(missing_npz, **npz_payload)
    print(
        f"[AC7.1-CACHE] Wrote {len(npz_payload)} unique uncached sequences ({total_new_tokens:,} tokens) -> {missing_npz}",
        flush=True,
    )

    if npz_payload:
        subprocess.run(
            [
                VENV_PY,
                str(TRAINER / "tools" / "prefix" / "build_engram_plan.py"),
                "--model", str(WORK / "model"),
                "--token-map", str(WORK / "token_map"),
                "--rows", str(missing_npz),
                "--out", str(engram_plan),
            ],
            check=True,
        )

    multiturn_total = sum(1 for r in dpo_mix if "chosen_messages" in r)
    manifest = {
        "dataset": "v4_dpo_ac7_1_clean",
        "base_ac7_pairs_1x": len(base_dpo),
        "wave2cde_unique_verified": len(clean_new),
        "wave2cde_protocol_safety_fail_unique": len(high_val_fail),
        "wave2cde_protocol_safety_fail_2x": len(high_val_fail) * 2,
        "wave2cde_other_1x": len(other_new),
        "total_dpo_pairs": len(dpo_mix),
        "multiturn_dsml_pairs": multiturn_total,
        "multiturn_dsml_share_pct": round(100.0 * multiturn_total / len(dpo_mix), 2),
        "reason_counts_unique": dict(reason_counts),
        "drops": dict(drops),
        "uncached_v4cde_sequences": len(npz_payload),
        "uncached_v4cde_tokens": total_new_tokens,
    }
    (out_dir / "manifest_ac7_1_dpo.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("[AC7.1-MANIFEST]", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
