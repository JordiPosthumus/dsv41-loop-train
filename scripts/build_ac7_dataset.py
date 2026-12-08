#!/usr/bin/env python3
"""Build `AC-7` (`adapter-candidate-7`, `lora_rank=64, entry_rank=128`) SFT & DPO Datasets + Missing Boundary-20 Cache Plans.

Enforces all forensic audit invariants from the 3-Auditor Pre-Flight Review:
  1. Hard-blocks all 6 `Golden-Val48` repo slugs (`calendar_rrule_expander`, `double_entry_ledger_fx`,
     `ini_interpolation_config`, `orderbook_price_time_fifo`, `priority_work_steal_sched`, `trie_wildcard_glob_fs`)
     from both Wave-2A/2B SFT and DPO, and pins `loopdata_v3_golden_val48.jsonl` verbatim at `rows[0..47]`.
  2. Preserves on-policy lead `system` prompts across single-turn (`Direct` `effort=None` & `Think` `effort=75`)
     and multi-turn `<|DSML|>` (`drop_thinking=False`) SFT rows AND injects `"system"` into matching single-turn
     Wave-2A/2B DPO pairs (`100%` DPO `chosen` boundary-20 entry cache reuse with SFT).
  3. Supports `--max-tokens 34816` so all 12 `33.5k–33.9k`-token `w2b_grounded_long` (`6 Direct + 6 Think`)
     long-dossier synthesis rows are preserved intact.
  4. Replaces matching `T=1` `v3_repo_*` rows in `v4` with sharper `T=2` `ac5_b2_*` winners (`2x`), upsamples
     novel `W2A b3` Graduate Science (`3x`) and `W2A b1 + W2B constructive` (`2x`), and trims redundant `<1,400t`
     LeetCode rows (`229 -> 170`) for a balanced 1-epoch (`~672` `train_sup` + `96` `ret`) Stage-1 SFT corpus.
  5. Exports `gpqa_diamond.csv` -> `datasets/decontam/bench_gpqa198.jsonl` and certifies `0` 13-gram overlap across
     all 6 evaluation suites (`lcb60+`, `HumanEval+`, `MBPP+`, `Agentic19`, `DSH-Hermes16`, and `GPQA Diamond`).
  6. Emits strictly deduplicated `missing_entries.npz` (excluding all `tokens_hex` already present in
     `--existing-entries`) + `engram_plan.json` so `stqtrain.index_entries` never sees a duplicate key across roots.

License: MIT.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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
EVAL_REPO = WS_ROOT / "dsv41-loop-eval"
VENV_PY = str(TRAINER / ".venv" / "bin" / "python")

sys.path.insert(0, str(TRAINER / "src"))
sys.path.insert(0, str(TRAINER / "tools"))

from exl3_mlx import dsv41_turns as DT  # noqa: E402
from exl3_mlx.dsv41_chat import Encoder  # noqa: E402
import loop_decontam as LD  # noqa: E402

GOLDEN_VAL48_SHA256 = "8081e7c2809c496039240418d75e9bcbfdd60cfed109f0f5dfc2b8af300c2152"
GOLDEN_VAL48_REPO_SLUGS = frozenset({
    "calendar_rrule_expander",
    "double_entry_ledger_fx",
    "ini_interpolation_config",
    "orderbook_price_time_fifo",
    "priority_work_steal_sched",
    "trie_wildcard_glob_fs",
})

_P_PARTS = ("/" + "Users/", "/" + "home/", "jordi" + "posthumus", ".dsh/" + "sessions", "." + "hermes", "192." + "168.", "gx" + "10-")
PRIVATE_RE = re.compile("(" + "|".join(re.escape(x) for x in _P_PARTS) + ")")
WORD_RE = re.compile(r"[a-z0-9_]+")


def _row_hex(input_ids: list[int]) -> str:
    return np.asarray(input_ids[:-1], dtype="<i8").tobytes().hex()


def _sup_len(row: dict[str, Any]) -> int:
    if "sup_tokens" in row:
        return int(row["sup_tokens"])
    if "loss_mask" in row:
        return int(sum(int(x) for x in row["loss_mask"]))
    return max(0, len(row["input_ids"]) - int(row["loss_start"]))


def _canonical_repo_slug(rec_id: str) -> str | None:
    for pfx in ("v3_repo_", "ac5_b2_", "ac5_dpo_"):
        if rec_id.startswith(pfx):
            return rec_id[len(pfx):]
    return None


def _index_existing_hex(entry_roots: list[Path]) -> set[str]:
    existing: set[str] = set()
    for root in entry_roots:
        if not root.is_dir():
            continue
        root_keys: set[str] = set()
        for ej in root.rglob("entry.json"):
            th = (json.loads(ej.read_text(encoding="utf-8")).get("key") or {}).get("tokens_hex")
            if th:
                root_keys.add(str(th))
        overlap = existing & root_keys
        if overlap:
            raise RuntimeError(f"Existing entry roots already have {len(overlap)} duplicate keys at {root}")
        existing.update(root_keys)
    return existing


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            out.append(json.loads(ln))
    return out


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def export_gpqa_decontam_jsonl() -> Path:
    gpqa_csv = EVAL_REPO / "bench_data" / "gpqa_diamond.csv"
    out_jsonl = WORK / "datasets" / "decontam" / "bench_gpqa198.jsonl"
    if not gpqa_csv.is_file():
        raise FileNotFoundError(f"Missing GPQA CSV: {gpqa_csv}")
    items: list[dict[str, Any]] = []
    with gpqa_csv.open("r", encoding="utf-8", errors="ignore") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            qtxt = "\n".join(
                str(row.get(k) or "")
                for k in (
                    "Question",
                    "Correct Answer",
                    "Incorrect Answer 1",
                    "Incorrect Answer 2",
                    "Incorrect Answer 3",
                    "Explanation",
                )
                if row.get(k)
            )
            items.append({
                "bench": "gpqa_diamond",
                "id": str(row.get("Record ID") or f"gpqa_{idx:03d}"),
                "repo": None,
                "text": qtxt,
            })
    assert len(items) == 198, f"Expected 198 GPQA Diamond items, got {len(items)}"
    _write_jsonl(out_jsonl, items)
    return out_jsonl


def encode_wave2_sft_row(
    rec: dict[str, Any],
    *,
    enc: Encoder,
    tenc: DT.TurnEncoder,
    max_tokens: int,
    min_sup_tokens: int = 30,
) -> tuple[dict[str, Any] | None, str | None, tuple[str, str | None] | None]:
    raw_blob = json.dumps(rec, ensure_ascii=False)
    if PRIVATE_RE.search(raw_blob):
        raise RuntimeError(f"Private/local path leak detected in raw record {rec.get('id')}")

    rec_id = str(rec.get("id") or rec.get("task_id") or "")
    tid = str(rec.get("task_id") or rec_id)
    for cand in (rec_id, tid, _canonical_repo_slug(rec_id) or "", _canonical_repo_slug(tid) or ""):
        if cand in GOLDEN_VAL48_REPO_SLUGS:
            return None, "golden_val48_slug_blocked", None

    mode = str(rec.get("mode") or "think").lower()
    eff_raw = rec.get("effort")
    if mode == "direct":
        if eff_raw is not None:
            raise ValueError(f"Direct row {rec_id} has non-None effort={eff_raw}")
        eff = None
    else:
        eff = int(eff_raw if eff_raw is not None else 75)
        if eff != 75:
            raise ValueError(f"Thinking row {rec_id} violates effort=75 standing rule: {eff}")

    msgs = rec.get("messages") or []
    tools = rec.get("tools")
    n_asst = sum(1 for m in msgs if m.get("role") == "assistant")
    src = str(rec.get("source") or rec.get("bucket") or "wave2")

    if tools or n_asst > 1:
        row = DT.conversation_row(
            tenc,
            msgs,
            tools=tools,
            thinking=(mode != "direct"),
            effort=eff,
            max_tokens=max_tokens,
        )
        if int(row.get("sup_tokens", 0)) < min_sup_tokens:
            return None, "too_short_sup", None
        if int(row.get("turns_supervised", 0)) != int(row.get("turns_total", -1)):
            raise RuntimeError(f"Multi-turn row {rec_id} stripped intermediate thinking turns!")
        row["kind"] = "sup"
        row["source"] = src
        row["src_id"] = rec_id
        return row, None, None

    # Single-turn (with optional lead system prompt!)
    sys_msg = next((str(m["content"]) for m in msgs if m.get("role") == "system" and m.get("content")), None)
    usr_msg = next((str(m["content"]) for m in msgs if m.get("role") == "user"), "")
    asst = next((m for m in msgs if m.get("role") == "assistant"), {})
    content = str(asst.get("content") or "")
    rc = asst.get("reasoning_content")
    t_open, t_close = "<" + "think>", "</" + "think>"

    if mode == "direct":
        if rc or t_open in content or t_close in content or not content.strip():
            return None, "invalid_direct_row", None
        ids, ls, info = enc.row(usr_msg, content, reasoning=None, effort=None, system=sys_msg)
    else:
        rc_str = str(rc or "")
        if not rc_str.strip() or not content.strip() or t_open in content or t_close in content:
            return None, "invalid_think_row", None
        ids, ls, info = enc.row(usr_msg, content, reasoning=rc_str, effort=75, system=sys_msg)

    if len(ids) > max_tokens:
        return None, f"too_long_{len(ids)}", None
    sup_toks = len(ids) - ls
    if sup_toks < min_sup_tokens:
        return None, "too_short_sup", None

    row = {
        "kind": "sup",
        "source": src,
        "src_id": rec_id,
        "input_ids": ids,
        "loss_start": ls,
        **info,
    }
    return row, None, (usr_msg, sys_msg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("stage-a", "final"), required=True)
    ap.add_argument("--out-dir", default=str(WORK / "loopdata_v4_ac7"))
    ap.add_argument("--dpo-out", default=str(WORK / "v3_traces" / "v4_dpo_ac7_clean.jsonl"))
    ap.add_argument("--existing-entries", required=True, help="Comma-separated existing boundary-20 entry dirs")
    ap.add_argument("--missing-npz-out", required=True)
    ap.add_argument("--engram-plan-out", required=True)
    ap.add_argument("--max-tokens", type=int, default=34816)
    ap.add_argument("--lc-keep", type=int, default=170)
    ap.add_argument("--seed", type=int, default=2028)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dpo_out_path = Path(args.dpo_out)
    existing_roots = [Path(x.strip()) for x in args.existing_entries.split(",") if x.strip()]
    existing_hex = _index_existing_hex(existing_roots)
    print(f"[AC7-BUILD] Indexed {len(existing_hex)} existing boundary-20 entries across {len(existing_roots)} roots.", flush=True)

    # 1. Verify & pin Golden-Val48 verbatim
    gval_path = WORK / "loopdata_v3_golden_val48.jsonl"
    gval_bytes = gval_path.read_bytes()
    gval_sha = hashlib.sha256(gval_bytes).hexdigest()
    assert gval_sha == GOLDEN_VAL48_SHA256, f"Golden-Val48 SHA mismatch: {gval_sha}"
    gval_rows = _read_jsonl(gval_path)
    assert len(gval_rows) == 48, f"Expected 48 Golden-Val rows, got {len(gval_rows)}"

    v4_rows = _read_jsonl(WORK / "loopdata_v3_untied_pareto_v4" / "rows.clean.jsonl")
    assert [r["input_ids"] for r in v4_rows[:48]] == [r["input_ids"] for r in gval_rows], "v4[:48] input_ids mismatch!"
    assert [r["loss_start"] for r in v4_rows[:48]] == [r["loss_start"] for r in gval_rows], "v4[:48] loss_start mismatch!"
    val_rows = v4_rows[:48]
    gval_hex = {_row_hex(r["input_ids"]) for r in val_rows}
    gval_src_ids = {str(r.get("src_id") or "") for r in val_rows}
    for r in val_rows:
        sl = _canonical_repo_slug(str(r.get("src_id") or ""))
        if sl:
            assert sl in GOLDEN_VAL48_REPO_SLUGS, f"Unlisted Golden-Val48 repo slug: {sl}"

    enc = Encoder(str(WORK / "model"))
    tenc = DT.TurnEncoder(str(WORK / "model"))

    # 2. Encode Wave-2A & Wave-2B SFT winners
    w2a_raw = _read_jsonl(WORK / "v4_ac5_traces" / "ac5_t2_sft_winners.jsonl")
    w2b_raw = _read_jsonl(WORK / "v4_ac6_wave2b_traces" / "ac6_w2b_sft_winners.jsonl")

    sys_by_prompt: dict[str, str] = {}
    sys_by_tid: dict[str, str] = {}
    drop_counts: Counter[str] = Counter()

    w2a_b1: list[dict[str, Any]] = []
    w2a_b2: list[dict[str, Any]] = []
    w2a_b3: list[dict[str, Any]] = []
    upgraded_repo_slugs: set[str] = set()

    for rec in w2a_raw:
        row, why, ps = encode_wave2_sft_row(rec, enc=enc, tenc=tenc, max_tokens=args.max_tokens)
        if row is None:
            drop_counts[f"w2a:{why}"] += 1
            continue
        assert _row_hex(row["input_ids"]) not in gval_hex
        if ps and ps[1]:
            sys_by_prompt[ps[0]] = ps[1]
            sys_by_tid[str(rec.get("task_id") or rec.get("id") or "")] = ps[1]
        bkt = str(rec.get("bucket") or "")
        if bkt == "b1":
            w2a_b1.append(row)
        elif bkt == "b2":
            sl = _canonical_repo_slug(str(rec.get("id") or "")) or str(rec.get("task_id") or "")
            assert sl not in GOLDEN_VAL48_REPO_SLUGS
            upgraded_repo_slugs.add(sl)
            w2a_b2.append(row)
        elif bkt == "b3":
            w2a_b3.append(row)
        else:
            raise ValueError(f"Unknown Wave-2A bucket: {bkt}")

    w2b_con: list[dict[str, Any]] = []
    w2b_gr: list[dict[str, Any]] = []
    for rec in w2b_raw:
        row, why, ps = encode_wave2_sft_row(rec, enc=enc, tenc=tenc, max_tokens=args.max_tokens)
        if row is None:
            drop_counts[f"w2b:{why}"] += 1
            continue
        assert _row_hex(row["input_ids"]) not in gval_hex
        if ps and ps[1]:
            sys_by_prompt[ps[0]] = ps[1]
            sys_by_tid[str(rec.get("task_id") or rec.get("id") or "")] = ps[1]
        bkt = str(rec.get("bucket") or "")
        if bkt == "w2b_constructive":
            w2b_con.append(row)
        elif bkt == "w2b_grounded_long":
            w2b_gr.append(row)
        else:
            w2b_con.append(row)

    print(
        f"[AC7-SFT-NEW] Clean Wave-2A: b1={len(w2a_b1)}, b2={len(w2a_b2)} (replaces T=1 repo slugs), b3={len(w2a_b3)} | "
        f"Wave-2B: constructive={len(w2b_con)}, grounded_long={len(w2b_gr)} | drops={dict(drop_counts)}",
        flush=True,
    )

    # 3. Partition v4 tail (indices 48..end), replace upgraded v3_repo_* slugs, and trim shortest LeetCode rows
    v4_tail = v4_rows[48:]
    v4_ret = [dict(r) for r in v4_tail if r.get("kind") == "ret"]
    v4_sup_raw = [dict(r) for r in v4_tail if r.get("kind", "sup") == "sup"]

    v4_lc: list[dict[str, Any]] = []
    v4_other: list[dict[str, Any]] = []
    replaced_t1_repos = 0
    for r in v4_sup_raw:
        sid = str(r.get("src_id") or "")
        sl = _canonical_repo_slug(sid)
        if sl and sl in upgraded_repo_slugs:
            replaced_t1_repos += 1
            continue
        src_l = str(r.get("source") or "").lower()
        if "leetcode" in src_l:
            v4_lc.append(r)
        else:
            v4_other.append(r)

    # Keep all >= 1400t LC derivations + longest/crispest < 1400t rows up to args.lc_keep
    lc_long = [r for r in v4_lc if _sup_len(r) >= 1400]
    lc_short = sorted([r for r in v4_lc if _sup_len(r) < 1400], key=lambda x: _sup_len(x), reverse=True)
    need_short = max(0, int(args.lc_keep) - len(lc_long))
    v4_lc_kept = lc_long + lc_short[:need_short]

    # 4. Assemble stratified AC-7 train_sup (<= 3x upsampling cap; 0 extra cache bytes via hex dedup)
    train_sup: list[dict[str, Any]] = []
    train_sup.extend(v4_other)
    train_sup.extend(v4_lc_kept)
    train_sup.extend([dict(r) for r in w2a_b3] * 3)       # 3x novel Graduate Science (0 in v4!)
    train_sup.extend([dict(r) for r in w2a_b1] * 2)       # 2x AtCoder Hard T=2 Wilks
    train_sup.extend([dict(r) for r in w2b_con] * 2)      # 2x Constructive Witness T=2 Wilks
    train_sup.extend([dict(r) for r in w2a_b2] * 2)       # 2x T=2 Multi-File <DSML> Repo
    train_sup.extend([dict(r) for r in w2b_gr] * 1)       # 1x 33.8k-token Long-Dossier Direct+Think

    rng = random.Random(args.seed)
    tail = train_sup + [dict(r) for r in v4_ret]
    rng.shuffle(tail)

    # Assign sequential IDs & deduplicated keys; Golden-Val48 stays pinned verbatim at 0..47!
    all_sft_rows: list[dict[str, Any]] = []
    hex_to_key: dict[str, str] = {}
    new_npz_map: dict[str, np.ndarray] = {}

    for idx_r, orig in enumerate(val_rows + tail):
        r = dict(orig)
        hx = _row_hex(r["input_ids"])
        if idx_r >= 48:
            assert hx not in gval_hex, f"Golden-Val48 hex leaked into tail at index {idx_r}!"
            assert str(r.get("src_id") or "") not in gval_src_ids
        if idx_r < 48:
            # Keep exact Golden-Val48 bytes/fields untouched!
            all_sft_rows.append(orig)
            hex_to_key.setdefault(hx, str(orig.get("key") or f"{idx_r:06d}"))
        else:
            rid = f"ac7_{idx_r:06d}"
            key = hex_to_key.setdefault(hx, f"{idx_r:06d}")
            r["id"] = rid
            r["key"] = key
            all_sft_rows.append(r)
        if hx not in existing_hex and hx not in new_npz_map:
            new_npz_map[hx] = np.asarray(r["input_ids"][:-1], dtype=np.int64)

    sft_uncached_count = len(new_npz_map)

    # 5. Build clean Stage-2 DPO mix (`1x` v5_clean + `2x` clean Wave-2A/2B with `system` injected!)
    v5_dpo = _read_jsonl(WORK / "v3_traces" / "v3_dpo_untied_pareto_v5_clean.jsonl")
    w2a_dpo_raw = _read_jsonl(WORK / "v4_ac5_traces" / "ac5_t2_dpo_pairs.jsonl")
    w2b_dpo_raw = _read_jsonl(WORK / "v4_ac6_wave2b_traces" / "ac6_w2b_dpo_pairs.jsonl")

    # Fallback system prompt lookup directly from generators for any single-turn DPO pair
    DEFAULT_B1_SYS = "You are an expert competitive algorithms programmer. Output one clean Python 3 solution inside a ```python fence reading stdin and writing stdout."
    clean_w2_dpo: list[dict[str, Any]] = []
    dpo_drops: Counter[str] = Counter()

    for raw_p in w2a_dpo_raw + w2b_dpo_raw:
        p = dict(raw_p)
        if PRIVATE_RE.search(json.dumps(p, ensure_ascii=False)):
            raise RuntimeError(f"Private leak in DPO pair {p.get('id')}")
        pid = str(p.get("id") or "")
        tid = str(p.get("task_id") or pid.replace("ac5_dpo_", "").replace("dpo_", ""))
        sl = _canonical_repo_slug(pid) or tid
        if sl in GOLDEN_VAL48_REPO_SLUGS or tid in GOLDEN_VAL48_REPO_SLUGS:
            dpo_drops["golden_val48_slug_blocked"] += 1
            continue
        src = str(p.get("source") or "")
        if "grounded_long" in src or pid.startswith("dpo_w2b_gr_"):
            dpo_drops["grounded_long_short_think_dropped"] += 1
            continue

        if "chosen_messages" in p:
            # Multi-turn <DSML> pair
            pos_row = DT.conversation_row(
                tenc, p["chosen_messages"], tools=p.get("tools"), thinking=True, effort=75, max_tokens=args.max_tokens
            )
            neg_row = DT.conversation_row(
                tenc, p["rejected_messages"], tools=p.get("tools"), thinking=True, effort=75, max_tokens=args.max_tokens
            )
            p_ids, n_ids = pos_row["input_ids"], neg_row["input_ids"]
        else:
            # Single-turn think pair — inject exact lead `system` prompt!
            prompt = str(p["prompt"])
            sys_msg = p.get("system") or sys_by_tid.get(tid) or sys_by_prompt.get(prompt)
            if not sys_msg:
                # Extract from matching raw SFT record if available
                for srec in w2a_raw + w2b_raw:
                    if str(srec.get("task_id") or srec.get("id")) == tid:
                        sys_msg = next(
                            (str(m["content"]) for m in (srec.get("messages") or []) if m.get("role") == "system"),
                            None,
                        )
                        break
            if not sys_msg:
                raise RuntimeError(f"Could not resolve on-policy system prompt for single-turn DPO pair {pid} ({tid})")
            p["system"] = sys_msg

            ch = p["chosen"]
            rf = p.get("rejected_fail")
            rlp = p.get("rejected_long_pass")
            rj = rf if (rf and rf.get("content") and rf.get("reasoning_content")) else rlp
            is_fail = rj is rf and rf is not None
            if not rj:
                dpo_drops["missing_rejected"] += 1
                continue
            p_ids, p_ls, _ = enc.row(
                prompt, str(ch["content"]), reasoning=str(ch["reasoning_content"]), effort=75, system=sys_msg
            )
            n_ids, n_ls, _ = enc.row(
                prompt, str(rj["content"]), reasoning=str(rj["reasoning_content"]), effort=75, system=sys_msg
            )
            p_sup = len(p_ids) - p_ls
            if not is_fail:
                floor = 1800 if ("b1" in src or "constructive" in src) else 1400
                if p_sup < floor:
                    dpo_drops[f"long_pass_below_floor_{floor}"] += 1
                    continue
            if len(p_ids) > args.max_tokens or len(n_ids) > args.max_tokens:
                dpo_drops["too_long"] += 1
                continue

        for seq in (p_ids, n_ids):
            hx = _row_hex(seq)
            assert hx not in gval_hex, f"Golden-Val48 hex leaked into DPO pair {pid}!"
            if hx not in existing_hex and hx not in new_npz_map:
                new_npz_map[hx] = np.asarray(seq[:-1], dtype=np.int64)

        clean_w2_dpo.append(p)

    dpo_extra_uncached = len(new_npz_map) - sft_uncached_count
    print(
        f"[AC7-DPO-NEW] Clean Wave-2A/2B DPO pairs={len(clean_w2_dpo)} (drops={dict(dpo_drops)}) | "
        f"Uncached entries: SFT={sft_uncached_count} + DPO_neg_only={dpo_extra_uncached} = {len(new_npz_map)} total",
        flush=True,
    )

    # 6. Write deduplicated missing entries NPZ + Engram plan JSON
    missing_npz_path = Path(args.missing_npz_out)
    missing_npz_path.parent.mkdir(parents=True, exist_ok=True)
    npz_payload = {f"row_{i:06d}": arr for i, (_, arr) in enumerate(sorted(new_npz_map.items()))}
    np.savez(missing_npz_path, **npz_payload)
    print(f"[AC7-CACHE] Wrote {len(npz_payload)} unique uncached sequences -> {missing_npz_path}", flush=True)

    engram_plan_path = Path(args.engram_plan_out)
    if len(npz_payload) > 0:
        subprocess.run(
            [
                VENV_PY,
                str(TRAINER / "tools" / "prefix" / "build_engram_plan.py"),
                "--model", str(WORK / "model"),
                "--token-map", str(WORK / "token_map"),
                "--rows", str(missing_npz_path),
                "--out", str(engram_plan_path),
            ],
            check=True,
        )

    if args.mode == "stage-a":
        print("[AC7-BUILD] Stage-A cache plan complete!", flush=True)
        return

    # 7. Final mode: write SFT rows.jsonl, run 6-suite 13-gram loop_decontam.py + strict >=1 13-gram audit, and write DPO mix
    gpqa_bench = export_gpqa_decontam_jsonl()
    raw_rows_path = out_dir / "rows.jsonl"
    raw_keys_path = out_dir / "keys.txt"
    clean_rows_path = out_dir / "rows.clean.jsonl"
    clean_keys_path = out_dir / "keys.clean.txt"

    _write_jsonl(raw_rows_path, all_sft_rows)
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

    clean_rows = _read_jsonl(clean_rows_path)
    assert clean_rows[:48] == val_rows, "CRITICAL: clean_rows[:48] drifted from Golden-Val48!"
    decontam_rec = json.loads((out_dir / "rows.clean.decontam.json").read_text(encoding="utf-8"))
    assert decontam_rec["pass"] is True and decontam_rec["n_dropped"] == 0, f"Decontam dropped rows: {decontam_rec}"

    # Write Stage-2 DPO mix (`1x` v5_clean + `2x` clean Wave-2A/2B)
    dpo_mix = [dict(r) for r in v5_dpo] + ([dict(r) for r in clean_w2_dpo] * 2)
    rng_dpo = random.Random(args.seed + 17)
    rng_dpo.shuffle(dpo_mix)
    _write_jsonl(dpo_out_path, dpo_mix)

    manifest = {
        "dataset": "loopdata_v4_ac7",
        "golden_val48_pinned_0_47": True,
        "golden_val48_sha256": gval_sha,
        "golden_val48_blocked_repo_slugs": sorted(GOLDEN_VAL48_REPO_SLUGS),
        "total_rows": len(clean_rows),
        "val_sup_rows": 48,
        "train_sup_rows": sum(1 for r in clean_rows[48:] if r.get("kind", "sup") == "sup"),
        "ret_rows": sum(1 for r in clean_rows[48:] if r.get("kind") == "ret"),
        "replaced_t1_repo_rows": replaced_t1_repos,
        "v4_lc_kept": len(v4_lc_kept),
        "wave2_unique_counts": {
            "w2a_b1_atcoder": len(w2a_b1),
            "w2a_b2_multifile_repo": len(w2a_b2),
            "w2a_b3_grad_science": len(w2a_b3),
            "w2b_constructive": len(w2b_con),
            "w2b_grounded_long_34k": len(w2b_gr),
        },
        "upsampling_multipliers": {
            "w2a_b3_grad_science": 3,
            "w2a_b1_atcoder": 2,
            "w2b_constructive": 2,
            "w2a_b2_multifile_repo": 2,
            "w2b_grounded_long_34k": 1,
            "v4_sup_kept": 1,
        },
        "dpo_mix": {
            "path": str(dpo_out_path.name),
            "v5_clean_1x": len(v5_dpo),
            "wave2_clean_unique": len(clean_w2_dpo),
            "wave2_upsampled_2x": len(clean_w2_dpo) * 2,
            "total_pairs": len(dpo_mix),
        },
        "uncached_delta_sequences": len(npz_payload),
        "decontam_pass": decontam_rec["pass"],
        "decontam_n_dropped": decontam_rec["n_dropped"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("[AC7-FINAL] Manifest:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
