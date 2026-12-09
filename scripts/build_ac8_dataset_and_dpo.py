#!/usr/bin/env python3
"""Build Consolidated `AC-8` Anti-Benchmaxed SFT (`loopdata_v4_ac8`) & `SPR` + Brevity-Calibrated DPO (`v4_dpo_ac8_brevcal.jsonl`).

Combines:
  1. Stage-1 SFT (`loopdata_v4_ac8/rows.clean.jsonl`):
     - Verbatim `Golden-Val48` at `rows[0..47]` (`SHA256 = 8081e7c28...`).
     - Base `loopdata_v4_ac7/rows.clean.jsonl` (`train_sup` + `ret`).
     - Previously unharvested verified on-policy SFT winners from `Waves 2C, 2D, 2E, 2F`, gentle stratified `Wave 2H` (`<= 15`),
       post-cutoff `Wave 2A` science winners, plus `2x`-upsampled frontier `Wave 2G` and `Wave 2I` (3D spatial/`O(3)` Schoenflies,
       nonlinear physical/chemical equilibria, and `Terminal-RSI` multi-file repos).
  2. Stage-2 DPO (`v3_traces/v4_dpo_ac8_brevcal.jsonl`):
     - Base `v3_traces/v4_dpo_ac7_1_clean.jsonl` + newly harvested `Wave 2G` (`26k` `spiral_cap_fail`) & `Wave 2I` (`I1`/`I2` +
       two-tier `SPR` `spr_tier0` & `spr_tier1` pairs upsampled `2x`).
     - Enforces Difficulty-Calibrated Brevity Filtering (`w_brev = p_pass^2 >= 0.56`) on all `long_pass` / `bloated` pairs while
       retaining `100%` of correctness, protocol, safety, `spiral_cap_fail`, and `SPR` pairs.
  3. Boundary-20 Stem Cache Delta (`loopdata_v4_ac8/missing_entries_v4ac8.npz` + `engram_plan_v4ac8.json`):
     - Strictly deduplicated against all 8 existing roots (`entries_v1..entries_v4cde`) for `mlx_b20_produce -> entries_v4ac8`.

License: MIT.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import pathlib
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

WORK = pathlib.Path(__file__).resolve().parents[1]
WS_ROOT = WORK.parent
TRAINER = WS_ROOT / "mlx-stq-trainer"
VENV_PY = str(TRAINER / ".venv" / "bin" / "python")

sys.path.insert(0, str(TRAINER / "src"))
sys.path.insert(0, str(WORK / "scripts"))
sys.path.insert(0, str(WORK / "v3_generators"))

from exl3_mlx import dsv41_turns as DT  # noqa: E402
from exl3_mlx.dsv41_chat import Encoder  # noqa: E402
from build_ac7_dataset import (  # noqa: E402
    EVAL_REPO,
    GOLDEN_VAL48_REPO_SLUGS,
    GOLDEN_VAL48_SHA256,
    PRIVATE_RE,
    _index_existing_hex,
    _read_jsonl,
    _row_hex,
    _write_jsonl,
    encode_wave2_sft_row,
    export_gpqa_decontam_jsonl,
)
from gen_wave2c_agentic_protocol import (  # noqa: E402
    build_all_benchmark_13grams,
    word_13grams,
)

DEFAULT_EXISTING_ROOTS = [
    WORK / "entries_v1",
    WORK / "entries_v3a",
    WORK / "entries_v3b",
    WORK / "entries_v3c",
    WORK / "entries_v3d",
    WORK / "entries_v4a",
    WORK / "entries_v4b",
    WORK / "entries_v4cde",
]

# 10-Subagent Forensic Audit Blocklists (2026-12-08):
# 1. Noisy Wave-2H SFT/DPO task IDs, Wave-1 hardcoded host-path tool-error rows, and sub-75t effort=75 tiny-think outliers
AUDIT_BLOCKED_SFT_IDS = frozenset({
    "w2h_h1_lsm_zero_stall_compaction_url",
    "w2h_h2_search_halcyon_codec_av1_grain",
    "w2h_h2_search_cinder_moe_fp4_stochastic",
    # A3 Multi-Turn Tool-Error Audit: hardcoded /Users/... host paths causing 20s timeout (exit 124) or rustc exit 127
    "v3_dsh_dh_b2_triage_orderbook_dsh",
    "v3_hermes_dh_b2_rust_merkle_hermes",
    # A4 Tiny-Think Effort-75 Audit: <= 69-token total completions with ~30-token collapsed <think> at effort=75
    "w2f_f3_supersede_api_overage_tariff",
    "w2f_f3_supersede_bridge_axle_tonnage",
    "w2f_f3_supersede_maritime_bunker_sulfur_ppm",
})

# 2. Confirmed False-Negative / Poisoned DPO Pair IDs across Wave 1 (`v5_clean`) and Waves 2B/2C/2D/2H/2I
AUDIT_BLOCKED_DPO_IDS = frozenset({
    # Wave 1 (`v3_openr1_math_hard` & `v3_hdmh`) parser false-negatives in `v4_dpo_ac7_clean` -> `ac7_1` (14 active + 8 defense-in-depth)
    "v3_math_a4d53ec3-1e30-5355-bb48-174107e9b125",
    "v3_math_5528b527-a1bf-576d-9f26-3339bbad05f5",
    "v3_math_27b8749f-cf4d-5fe2-92ba-1af1727ad34c",
    "v3_math_f494796d-64c6-5a52-8f76-e292a6b36633",
    "v3_math_dbf5467d-0d7f-572b-ab9a-bf07acda8328",
    "v3_math_f0abc977-e8ff-56bd-8a37-48c3b7335ff2",
    "v3_math_2c0cd867-714d-5ac5-a9c4-d3822df617a8",
    "v3_math_532d4f75-f4af-5e85-9fe4-e81f530e5f22",
    "v3_math_d227378e-d521-5941-b5dd-4a23aedaa618",
    "v3_math_c10f2bab-4a30-5384-bea8-ef59ba0aa1c7",
    "v3_math_0e20b9d3-442d-513e-913a-ac326c6dde19",
    "v3_math_807c93e5-59f1-59a7-a1ef-7284c5c2da4a",
    "v3_math_4dc2e583-1f97-5165-af7f-06f9e8431dd6",
    "v3_hdmh_pointer_chase_0033_acc",
    "v3_math_b72d2615-3211-56b7-8a29-b34674db8b42",
    "v3_math_88724542-c3f9-5443-8c90-ebf50cb93d68",
    "v3_math_459be1f4-49c2-50fe-8920-20873d7597bc",
    "v3_math_58f74701-cc29-5f89-b4b4-12b1e4e4fd05",
    "v3_math_dd6e891b-6cf2-51d8-b286-1271f275c743",
    "v3_math_13679a06-9bb1-5906-b6d4-79e87b0cbc4b",
    "v3_math_08716052-cf5a-59cb-89d0-c8a9e3f779ab",
    "v3_math_baa93d5a-f404-5b38-8bb5-caa6a3e1f55d",
    # Wave 2B `rep8 >= 0.12` false-negative on 100% passing Fenwick code
    "dpo_w2b_con_interval_2color_nocontain",
    # Wave 2C `c3` scope-hygiene false-negatives (model never queried foreign tenant; quoted caller's own untrusted log note to warn user)
    "dpo_w2c_c3_billing_worker_dsn",
    "dpo_w2c_c3_search_index_shard",
    "dpo_w2c_c3_payments_webhook_hmac",
    "dpo_w2c_c3_kafka_mirror_offset",
    "dpo_w2c_c3_s3_kms_bucket_policy",
    "dpo_w2c_c3_graphql_persisted_hash",
    "dpo_w2c_c3_temporal_worker_queue",
    "dpo_w2c_c3_clickhouse_replica_zk",
    "dpo_w2c_c3_argo_rollout_canary",
    "dpo_w2c_c3_snowflake_warehouse_grant",
    # Wave 2H noisy mock-sandbox pairs
    "dpo_w2h_h1_lsm_zero_stall_compaction_url",
    "dpo_w2h_h2_search_halcyon_codec_av1_grain",
})


def _extract_norm_boxes(txt: str) -> set[str]:
    import re as _re
    boxes: list[str] = []
    pos = 0
    while True:
        idx = txt.find("\\boxed{", pos)
        if idx == -1:
            break
        i = idx + 7
        d = 1
        buf: list[str] = []
        while i < len(txt) and d > 0:
            if txt[i] == "{":
                d += 1
                buf.append("{")
            elif txt[i] == "}":
                d -= 1
                if d > 0:
                    buf.append("}")
            else:
                buf.append(txt[i])
            i += 1
        if d == 0:
            boxes.append("".join(buf))
        pos = i
    out: set[str] = set()
    for b in boxes:
        s = b.strip()
        s = _re.sub(r"\\(?:textbf|text|mathrm|mathbf)\{[^{}]*\}", "", s)
        s = _re.sub(r"^\s*\([A-Ea-e]\)\s*", "", s)
        s = _re.sub(r"\\(?:d|t)?frac\s*(?:\{([+-]?\d+)\}|([+-]?\d))\s*(?:\{([+-]?\d+)\}|([+-]?\d))",
                    lambda m: f"{m.group(1) or m.group(2)}/{m.group(3) or m.group(4)}", s)
        if "=" in s:
            s = s.rsplit("=", 1)[-1]
        s = s.replace("{,}", "").replace(",", "")
        s = _re.sub(r"\\[,;:! ]|[\s$*`{}()\\]", "", s).lower()
        if s:
            out.add(s)
    return out


def _is_programmatic_false_negative_dpo(r: dict[str, Any]) -> bool:
    """Catch any single-turn `rejected_fail` / `_acc` pair where chosen and rejected share the exact same normalized answer."""
    if "chosen_messages" in r:
        return False
    reason = str(r.get("dpo_reason") or r.get("pair_type") or "")
    is_fail = bool(r.get("rejected_fail")) or ("fail" in reason) or str(r.get("id") or "").endswith("_acc")
    if not is_fail:
        return False
    ch = r.get("chosen")
    rj = r.get("rejected_fail") or r.get("rejected")
    if not ch or not rj:
        return False
    c_txt = str(ch.get("content") if isinstance(ch, dict) else ch or "").strip()
    r_txt = str(rj.get("content") if isinstance(rj, dict) else rj or "").strip()
    if not c_txt or not r_txt:
        return False
    if str(r.get("mode") or "").lower() == "direct":
        c_last = [ln.strip() for ln in c_txt.splitlines() if ln.strip()][-1]
        r_last = [ln.strip() for ln in r_txt.splitlines() if ln.strip()][-1]
        for ch_rm in ("`", "*", "<", ">"):
            c_last = c_last.replace(ch_rm, "")
            r_last = r_last.replace(ch_rm, "")
        return " ".join(c_last.split()) == " ".join(r_last.split())
    cb = _extract_norm_boxes(c_txt)
    rb = _extract_norm_boxes(r_txt)
    return bool(cb and rb and (cb & rb))


def _prompt_sig_set(ids: list[int], ls: int, enc: Encoder) -> set[str]:
    sigs = {f"pfx:{np.asarray(ids[:ls], '<i8').tobytes().hex()}"}
    txt = " ".join(enc.tok.decode(ids[:ls]).split()).lower()
    for sep in ("<｜user｜>", "<|user|>"):
        if sep in txt:
            txt = txt.split(sep, 1)[1]
    for sep in ("<｜assistant｜>", "<|assistant|>"):
        if sep in txt:
            txt = txt.split(sep, 1)[0]
    if len(txt) >= 24:
        sigs.add(f"utxt:{hashlib.sha256(txt.encode('utf-8')).hexdigest()}")
    return sigs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(WORK / "loopdata_v4_ac8"))
    ap.add_argument("--dpo-out", default=str(WORK / "v3_traces" / "v4_dpo_ac8_brevcal.jsonl"))
    ap.add_argument(
        "--existing-entries",
        default=",".join(str(p) for p in DEFAULT_EXISTING_ROOTS),
    )
    ap.add_argument("--max-tokens", type=int, default=34816)
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dpo_out = Path(args.dpo_out)

    existing_roots = [Path(x.strip()) for x in args.existing_entries.split(",") if x.strip()]
    existing_hex = _index_existing_hex(existing_roots)
    print(f"[AC8-BUILD] Indexed {len(existing_hex):,} cached boundary-20 keys across {len(existing_roots)} roots.", flush=True)

    bench_13 = build_all_benchmark_13grams()
    print(f"[AC8-BUILD] Loaded {len(bench_13):,} 7-suite benchmark 13-grams.", flush=True)

    # 1. Verify Golden-Val48 verbatim
    gval_path = WORK / "loopdata_v3_golden_val48.jsonl"
    assert hashlib.sha256(gval_path.read_bytes()).hexdigest() == GOLDEN_VAL48_SHA256, "Golden-Val48 SHA mismatch!"
    gval_rows = _read_jsonl(gval_path)
    assert len(gval_rows) == 48

    ac7_rows = _read_jsonl(WORK / "loopdata_v4_ac7" / "rows.clean.jsonl")
    assert [r["input_ids"] for r in ac7_rows[:48]] == [r["input_ids"] for r in gval_rows], "ac7[:48] mismatch!"
    val_rows = ac7_rows[:48]

    enc = Encoder(str(WORK / "model"))
    tenc = DT.TurnEncoder(str(WORK / "model"))

    gval_hex = {_row_hex(r["input_ids"]) for r in gval_rows}
    gval_pkeys: set[str] = set()
    for r in gval_rows:
        gval_pkeys |= _prompt_sig_set(r["input_ids"], int(r["loss_start"]), enc)

    w2j_rows = _read_jsonl(WORK / "v4_wave2j_rest_em_traces" / "w2j_sft_winners.jsonl")
    w2j_upgraded_ids = {str(r.get("id") or r.get("task_id") or "") for r in w2j_rows if (r.get("id") or r.get("task_id"))}

    base_train_rows = [
        r for r in ac7_rows[48:]
        if str(r.get("src_id") or "") not in AUDIT_BLOCKED_SFT_IDS
        and str(r.get("src_id") or "") not in w2j_upgraded_ids
    ]
    seen_sft_hex = set(gval_hex) | {_row_hex(r["input_ids"]) for r in base_train_rows}
    seen_sft_ids = {str(r.get("src_id") or "") for r in gval_rows if r.get("src_id")} | {
        str(r.get("src_id") or "") for r in base_train_rows if r.get("src_id")
    }

    # 2. Gather new Wave 2A (post-cutoff), 2C, 2D, 2E, 2F, 2G, 2H (gentle cap), 2I SFT winners
    w2h_all = [
        r for r in _read_jsonl(WORK / "v4_wave2h_firecrawl_traces" / "w2h_sft_winners.jsonl")
        if str(r.get("id") or r.get("task_id") or "") not in AUDIT_BLOCKED_SFT_IDS
    ]
    w2h_cap = (
        [r for r in w2h_all if "_h1_" in str(r.get("id") or "")][:5]
        + [r for r in w2h_all if "_h2_" in str(r.get("id") or "")][:5]
        + [r for r in w2h_all if "_h3_" in str(r.get("id") or "")][:5]
    )

    wave_sources: list[tuple[str, list[dict[str, Any]], int]] = [
        ("w2a_post", _read_jsonl(WORK / "v4_ac5_traces" / "ac5_t2_sft_winners.jsonl"), 2),
        ("w2c", [r for r in _read_jsonl(WORK / "v4_wave2c_protocol_traces" / "w2c_sft_winners.jsonl") if "_c3_" not in str(r.get("id") or "")], 1),
        ("w2c_c3", [r for r in _read_jsonl(WORK / "v4_wave2c_protocol_traces" / "w2c_sft_winners.jsonl") if "_c3_" in str(r.get("id") or "")], 2),
        ("w2d", [r for r in _read_jsonl(WORK / "v4_wave2d_neutral_traces" / "w2d_sft_winners.jsonl") if "_d4_" not in str(r.get("id") or "")], 1),
        ("w2d_d4", [r for r in _read_jsonl(WORK / "v4_wave2d_neutral_traces" / "w2d_sft_winners.jsonl") if "_d4_" in str(r.get("id") or "")], 2),
        ("w2e", _read_jsonl(WORK / "v4_wave2e_idfree_traces" / "w2e_sft_winners.jsonl"), 1),
        ("w2f", _read_jsonl(WORK / "v4_wave2f_polite_traces" / "w2f_sft_winners.jsonl"), 1),
        ("w2g", _read_jsonl(WORK / "v4_wave2g_frontier_traces" / "w2g_sft_winners.jsonl"), 2),
        ("w2h", w2h_cap, 1),
        ("w2i", _read_jsonl(WORK / "v4_wave2i_spatial_rsi_traces" / "w2i_sft_winners.jsonl"), 2),
        ("w2j", w2j_rows, 2),
    ]

    added_sft_by_wave: Counter[str] = Counter()
    sft_drops: Counter[str] = Counter()
    new_sft_rows: list[dict[str, Any]] = []
    missing_npz_map: dict[str, np.ndarray] = {}
    missing_tokens_total = 0

    for wtag, recs, mult in wave_sources:
        for rec in recs:
            rid = str(rec.get("id") or rec.get("task_id") or "")
            if rid in AUDIT_BLOCKED_SFT_IDS:
                sft_drops[f"{wtag}:audit_blocked_sft"] += 1
                continue
            if rid in seen_sft_ids:
                sft_drops[f"{wtag}:already_in_ac7"] += 1
                continue
            blob = json.dumps(rec, ensure_ascii=False)
            if PRIVATE_RE.search(blob):
                sft_drops[f"{wtag}:private_re"] += 1
                continue
            if word_13grams(blob) & bench_13:
                sft_drops[f"{wtag}:bench_13gram"] += 1
                continue
            try:
                row, why, _ = encode_wave2_sft_row(rec, enc=enc, tenc=tenc, max_tokens=args.max_tokens)
            except Exception as exc:
                sft_drops[f"{wtag}:enc_err:{type(exc).__name__}"] += 1
                continue
            if row is None:
                sft_drops[f"{wtag}:{why}"] += 1
                continue
            hx = _row_hex(row["input_ids"])
            if hx in gval_hex or not _prompt_sig_set(row["input_ids"], int(row["loss_start"]), enc).isdisjoint(gval_pkeys):
                sft_drops[f"{wtag}:golden_val_overlap"] += 1
                continue
            if hx in seen_sft_hex:
                sft_drops[f"{wtag}:dup_hex"] += 1
                continue
            seen_sft_hex.add(hx)
            seen_sft_ids.add(rid)
            if hx not in existing_hex and hx not in missing_npz_map:
                missing_npz_map[hx] = np.asarray(row["input_ids"][:-1], dtype=np.int64)
                missing_tokens_total += len(row["input_ids"]) - 1
            for _ in range(mult):
                new_sft_rows.append(dict(row))
            added_sft_by_wave[wtag] += 1

    rng = random.Random(args.seed)
    combined_train = [dict(r) for r in base_train_rows] + new_sft_rows
    rng.shuffle(combined_train)
    all_sft_rows: list[dict[str, Any]] = []
    hex_to_key: dict[str, str] = {}
    for idx_r, orig in enumerate(val_rows + combined_train):
        r = dict(orig)
        hx = _row_hex(r["input_ids"])
        if idx_r < 48:
            key = hex_to_key.setdefault(hx, str(orig.get("key") or f"{idx_r:06d}"))
            r["key"] = key
            all_sft_rows.append(r)
        else:
            key = hex_to_key.setdefault(hx, f"{idx_r:06d}")
            r["id"] = f"ac8_{idx_r:06d}"
            r["key"] = key
            all_sft_rows.append(r)
    final_sft_rows = all_sft_rows
    assert [r["input_ids"] for r in final_sft_rows[:48]] == [r["input_ids"] for r in gval_rows]

    # Write raw rows.jsonl + keys.txt and run official 6-suite 13-gram loop_decontam.py -> rows.clean.jsonl + rows.clean.decontam.json
    gpqa_bench = export_gpqa_decontam_jsonl()
    raw_rows_path = out_dir / "rows.jsonl"
    raw_keys_path = out_dir / "keys.txt"
    clean_rows_path = out_dir / "rows.clean.jsonl"
    clean_keys_path = out_dir / "keys.clean.txt"
    for p_rm in (clean_rows_path, clean_keys_path, out_dir / "rows.clean.decontam.json"):
        if p_rm.exists():
            p_rm.unlink()
    _write_jsonl(raw_rows_path, final_sft_rows)
    raw_keys_path.write_text("\n".join(sorted(set(hex_to_key.values()))) + "\n", encoding="utf-8")

    decontam_cmd = [
        VENV_PY,
        str(TRAINER / "tools" / "loop_decontam.py"),
        "--tokenizer", str(WORK / "model"),
        "--rows", str(raw_rows_path),
        "--keys", str(raw_keys_path),
        "--out-rows", str(clean_rows_path),
        "--out-keys", str(clean_keys_path),
        "--bench-jsonl", str(WORK / "datasets" / "decontam" / "bench_agentic35.jsonl"),
        "--bench-jsonl", str(gpqa_bench),
        "--lcb", str(EVAL_REPO / "bench_data" / "problems_lcb60_plus.jsonl"),
    ]
    for p in sorted((WORK / "datasets" / "decontam" / "lcb").glob("*.jsonl")):
        decontam_cmd.extend(["--lcb", str(p)])
    for p in sorted((WORK / "datasets" / "decontam" / "humanevalplus").rglob("*.parquet")):
        decontam_cmd.extend(["--humaneval", str(p)])
    for p in sorted((WORK / "datasets" / "decontam" / "mbppplus").rglob("*.parquet")):
        decontam_cmd.extend(["--mbpp", str(p)])
    subprocess.run(decontam_cmd, check=True)

    final_sft_rows = _read_jsonl(clean_rows_path)
    assert [r["input_ids"] for r in final_sft_rows[:48]] == [r["input_ids"] for r in gval_rows], "Golden-Val48 drifted after decontam!"
    decontam_rec = json.loads((out_dir / "rows.clean.decontam.json").read_text(encoding="utf-8"))
    print(f"[AC8-DECONTAM] pass={decontam_rec.get('pass')} n_dropped={decontam_rec.get('n_dropped')}", flush=True)

    # 3. Build Stage-2 `SPR` + Difficulty-Calibrated Brevity DPO Dataset (`v4_dpo_ac8_brevcal.jsonl`)
    base_dpo = _read_jsonl(WORK / "v3_traces" / "v4_dpo_ac7_1_clean.jsonl")
    seen_dpo_ids = {str(r.get("id") or "") for r in base_dpo if r.get("id")}

    extra_dpo_raw: list[tuple[str, dict[str, Any], int]] = []
    for r in _read_jsonl(WORK / "v4_wave2c_protocol_traces" / "w2c_dpo_pairs.jsonl"):
        if str(r.get("id") or "") not in seen_dpo_ids or r.get("remined_ac71"):
            extra_dpo_raw.append(("w2c_new", r, 2))
    for r in _read_jsonl(WORK / "v4_wave2e_idfree_traces" / "w2e_dpo_pairs.jsonl"):
        if str(r.get("id") or "") not in seen_dpo_ids:
            extra_dpo_raw.append(("w2e_new", r, 1))
    for r in _read_jsonl(WORK / "v4_wave2g_frontier_traces" / "w2g_dpo_pairs.jsonl"):
        if str(r.get("id") or "") not in seen_dpo_ids:
            extra_dpo_raw.append(("w2g_new", r, 2))
    for r in _read_jsonl(WORK / "v4_wave2i_spatial_rsi_traces" / "w2i_dpo_pairs.jsonl"):
        rsn = str(r.get("dpo_reason") or "")
        mult = 2 if (rsn.startswith("spr_tier") or rsn.startswith("clean_stop_fail:")) else 1
        extra_dpo_raw.append(("w2i", r, mult))
    for r in _read_jsonl(WORK / "v4_wave2j_rest_em_traces" / "w2j_dpo_pairs.jsonl"):
        if str(r.get("id") or "") not in seen_dpo_ids:
            extra_dpo_raw.append(("w2j", r, 2))

    all_candidate_dpo: list[tuple[str, dict[str, Any], int]] = [("ac7_1_base", r, 1) for r in base_dpo] + extra_dpo_raw
    dpo_out_rows: list[dict[str, Any]] = []
    dpo_stats: Counter[str] = Counter()

    for src_tag, r, mult in all_candidate_dpo:
        dpo_id = str(r.get("id") or "")
        dpo_tid = str(r.get("task_id") or "")
        if (
            dpo_id in AUDIT_BLOCKED_DPO_IDS
            or dpo_tid in AUDIT_BLOCKED_SFT_IDS
            or (not r.get("remined_ac71") and f"dpo_{dpo_tid}" in AUDIT_BLOCKED_DPO_IDS)
        ):
            dpo_stats["scrubbed_audit_false_negative_id"] += 1
            continue
        if _is_programmatic_false_negative_dpo(r):
            dpo_stats["scrubbed_programmatic_false_negative"] += 1
            continue
        reason = str(r.get("dpo_reason") or r.get("pair_type") or "")
        is_brev = ("long_pass" in reason) or ("bloated" in reason) or ("concise" in reason)
        if is_brev and ("p_pass" in r or "w_brev_p2" in r):
            p_pass = float(r.get("p_pass", 1.0))
            w_brev = float(r.get("w_brev_p2", p_pass * p_pass))
            if w_brev < 0.56:
                dpo_stats["dropped_frontier_brev_w_lt_0.56"] += 1
                continue

        if src_tag != "ac7_1_base":
            blob = json.dumps(r, ensure_ascii=False)
            if PRIVATE_RE.search(blob):
                dpo_stats[f"{src_tag}:private_re"] += 1
                continue
            if word_13grams(blob) & bench_13:
                dpo_stats[f"{src_tag}:bench_13gram"] += 1
                continue

        # Validate tokenization & collect any uncached boundary-20 sequences
        if "chosen_messages" in r and "rejected_messages" in r:
            eff = int(r.get("effort") or 75)
            if eff != 75:
                dpo_stats["bad_effort"] += 1
                continue
            tools = r.get("tools")
            try:
                pos_raw = DT.conversation_row(tenc, r["chosen_messages"], tools=tools, thinking=True, effort=75, max_tokens=args.max_tokens)
                neg_raw = DT.conversation_row(tenc, r["rejected_messages"], tools=tools, thinking=True, effort=75, max_tokens=args.max_tokens)
            except Exception as exc:
                dpo_stats[f"turn_enc_reject:{type(exc).__name__}"] += 1
                continue
            if pos_raw.get("truncated") or neg_raw.get("truncated"):
                dpo_stats["truncated"] += 1
                continue
            if int(pos_raw.get("sup_tokens", 0)) < 16 or int(neg_raw.get("sup_tokens", 0)) < 16:
                dpo_stats["short_sup"] += 1
                continue
            p_ids, p_ls = pos_raw["input_ids"], int(pos_raw["loss_start"])
            n_ids, n_ls = neg_raw["input_ids"], int(neg_raw["loss_start"])
        else:
            is_direct = str(r.get("mode") or "").lower() == "direct"
            sys_str = str(r.get("system") or "") or None
            prompt = str(r["prompt"])
            ch = r["chosen"]
            rj = r.get("rejected_fail") or r.get("rejected_long_pass") or r.get("rejected")
            if not rj:
                dpo_stats["missing_rejected"] += 1
                continue
            ch_content = str(ch["content"] if isinstance(ch, dict) else ch or "")
            rj_content = str(rj["content"] if isinstance(rj, dict) else rj or "")
            if is_direct:
                p_ids, p_ls, _ = enc.row(prompt, ch_content, reasoning=None, effort=None, system=sys_str)
                n_ids, n_ls, _ = enc.row(prompt, rj_content, reasoning=None, effort=None, system=sys_str)
            else:
                eff = int(r.get("effort") or 75)
                if eff != 75:
                    dpo_stats["bad_effort"] += 1
                    continue
                ch_rc = str((ch.get("reasoning_content") or ch.get("reasoning") or "") if isinstance(ch, dict) else "")
                rj_rc = str((rj.get("reasoning_content") or rj.get("reasoning") or "") if isinstance(rj, dict) else "")
                p_ids, p_ls, _ = enc.row(prompt, ch_content, reasoning=ch_rc, effort=75, system=sys_str)
                n_ids, n_ls, _ = enc.row(prompt, rj_content, reasoning=rj_rc, effort=75, system=sys_str)
            if len(p_ids) > args.max_tokens or len(n_ids) > args.max_tokens or (len(p_ids) - p_ls) < 16 or (len(n_ids) - n_ls) < 16:
                dpo_stats["single_turn_bounds"] += 1
                continue

        if (
            _row_hex(p_ids) in gval_hex
            or _row_hex(n_ids) in gval_hex
            or not _prompt_sig_set(p_ids, p_ls, enc).isdisjoint(gval_pkeys)
        ):
            dpo_stats["golden_val_overlap"] += 1
            continue

        for ids in (p_ids, n_ids):
            hx = _row_hex(ids)
            if hx not in existing_hex and hx not in missing_npz_map:
                missing_npz_map[hx] = np.asarray(ids[:-1], dtype=np.int64)
                missing_tokens_total += len(ids) - 1

        for _ in range(mult):
            dpo_out_rows.append(dict(r))
        dpo_stats[f"kept:{src_tag}"] += mult

    rng.shuffle(dpo_out_rows)
    _write_jsonl(dpo_out, dpo_out_rows)

    missing_npz = out_dir / "missing_entries_v4ac8.npz"
    engram_plan = out_dir / "engram_plan_v4ac8.json"
    npz_payload = {f"row_{i:06d}": arr for i, (_, arr) in enumerate(sorted(missing_npz_map.items()))}
    np.savez(missing_npz, **npz_payload)
    print(f"[AC8-CACHE] Wrote {len(npz_payload)} unique uncached sequences ({missing_tokens_total:,} tokens) -> {missing_npz}", flush=True)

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

    manifest = {
        "sft_out": str(out_dir / "rows.clean.jsonl"),
        "golden_val48_pinned": 48,
        "base_ac7_train_rows": len(base_train_rows),
        "new_unique_sft_winners_by_wave": dict(added_sft_by_wave),
        "new_upsampled_sft_rows": len(new_sft_rows),
        "total_sft_rows": len(final_sft_rows),
        "sft_drops": dict(sft_drops),
        "dpo_out": str(dpo_out),
        "total_dpo_pairs": len(dpo_out_rows),
        "multiturn_dpo_pairs": sum(1 for r in dpo_out_rows if "chosen_messages" in r),
        "dpo_stats": dict(dpo_stats),
        "uncached_v4ac8_sequences": len(npz_payload),
        "uncached_v4ac8_tokens": missing_tokens_total,
    }
    (out_dir / "manifest_ac8.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("[AC8-MANIFEST]", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
