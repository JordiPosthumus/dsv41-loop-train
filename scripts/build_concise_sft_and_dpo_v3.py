#!/usr/bin/env python3
"""Build De-Bloated On-Policy Loop SFT (`loopdata_v3_concise_agentic_v3`) + Curated Stage-2 DPO (`v3_dpo_curated_concise.jsonl`)
and a single unified `entries_v3d_combined.npz` for missing boundary-20 entries.

100% Standing-Rule Compliant:
  - 100% whole-row selection (ZERO edits/stripping inside `reasoning_content`).
  - 100% `effort == 75` ("high") for all thinking rows/pairs; `thinking == False` (`effort is None`) for all Direct rows/pairs.
  - Direct-only `ret` bucket (`--n-stock-ret 0 --n-classic-lit 0`) so KL retention NEVER clamps `</think>` to 1-pass Stock.
  - Monotonic conciseness + accuracy DPO selection (`len(y-) >= 1.15 * len(y+)` on `fail`, `>= 1.75x` on `long_pass`).
  - Bit-identical 48-row `loopdata_v3_golden_val48.jsonl` + strict 13-gram `loop_decontam.py` verification.
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import json
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

WORK = Path(str(_WS_ROOT / "dsv41-loop-train"))
TRAINER_ROOT = Path(str(_WS_ROOT / "mlx-stq-trainer"))
EVAL_BENCH = Path(str(_WS_ROOT / "dsv41-loop-eval/bench_data"))
sys.path.insert(0, str(TRAINER_ROOT / "src"))

from exl3_mlx import dsv41_turns as DT  # noqa: E402
from exl3_mlx.dsv41_chat import Encoder  # noqa: E402

WAIT_CS_RE = re.compile(r"\bWait\b")
CODE_DRAFT_RE = re.compile(r"```python|^import sys\b|^def main\s*\(", flags=re.MULTILINE)


def _read_jsonl(p: Path) -> list[dict[str, Any]]:
    if not p.is_file():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(p: Path, rows: list[dict[str, Any]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def _count_waits(rea: str) -> int:
    return len(WAIT_CS_RE.findall(rea or ""))


def _count_code_drafts(rea: str) -> int:
    return len(CODE_DRAFT_RE.findall(rea or ""))


def _row_hex(ids: list[int]) -> str:
    return np.asarray(ids[:-1], "<i8").tobytes().hex()


def _index_entries_hex(roots: list[Path]) -> set[str]:
    out: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for ej in root.rglob("entry.json"):
            try:
                th = (json.loads(ej.read_text(encoding="utf-8")).get("key") or {}).get("tokens_hex")
                if th:
                    out.add(th)
            except Exception:
                pass
    return out


def _prompt_sig(ids: list[int], ls: int, enc: Encoder) -> set[str]:
    import hashlib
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
    enc = Encoder(str(WORK / "model"))
    tenc = DT.TurnEncoder(str(WORK / "model"))
    entry_roots = [WORK / "entries_v1", WORK / "entries_v3a", WORK / "entries_v3b", WORK / "entries_v3c"]
    cached_hex = _index_entries_hex(entry_roots)
    print(f"[build-concise-v3] Indexed {len(cached_hex)} existing boundary-20 entries across v1..v3c")

    gval_path = WORK / "loopdata_v3_golden_val48.jsonl"
    gval_rows = _read_jsonl(gval_path)
    assert len(gval_rows) == 48, f"Expected 48 golden val rows, got {len(gval_rows)}"
    gval_hex = {_row_hex(r["input_ids"]) for r in gval_rows}
    gval_pkeys: set[str] = set()
    for r in gval_rows:
        gval_pkeys |= _prompt_sig(r["input_ids"], int(r["loss_start"]), enc)

    # ------------------------------------------------------------------
    # PART 1: Whole-row de-bloated SFT source JSONLs
    # ------------------------------------------------------------------
    # 1a. Wilks-20 Hard (`v3_concise_traces.jsonl`)
    # Always preserve any row belonging to Golden-Val48 so pinned Golden-Val check stays 100% intact,
    # while de-bloating train candidates and sorting LC Hard by crispness so --n-lc-hard 190 picks the crispest!
    wilks_raw = _read_jsonl(WORK / "v3_traces" / "v3_concise_traces.jsonl")
    wilks_scored: list[tuple[int, int, int, dict[str, Any]]] = []
    wilks_drops = Counter()
    for r in wilks_raw:
        eff = int(r.get("effort") or 75)
        if eff != 75:
            wilks_drops["bad_effort"] += 1
            continue
        msgs = r.get("messages") or []
        u = next((m.get("content") for m in msgs if m.get("role") == "user"), "") or ""
        asst = next((m for m in msgs if m.get("role") == "assistant"), {}) or {}
        ans = str(asst.get("content") or "")
        rea = str(asst.get("reasoning_content") or "")
        ids, ls, _ = enc.row(u, ans, reasoning=rea, effort=75)
        hx = _row_hex(ids)
        sup_tok = len(ids) - ls
        waits = _count_waits(rea)
        drafts = _count_code_drafts(rea)
        src = str(r.get("source") or "").lower()
        is_lc = "leetcode" in src
        is_math = "math" in src and "gamedev" not in src and "cpp" not in src
        if hx not in gval_hex:
            if is_lc or is_math:
                if sup_tok > 4200 or waits > 5 or drafts > 2:
                    wilks_drops[f"tail_spiral_{'lc' if is_lc else 'math'}"] += 1
                    continue
            else:
                if sup_tok > 5500 or waits > 6:
                    wilks_drops["tail_spiral_systems"] += 1
                    continue
        # Sort key puts scarce non-LC first, then crispest LC Hard first!
        wilks_scored.append((1 if is_lc else 0, sup_tok, waits, r))

    wilks_scored.sort(key=lambda t: (t[0], t[1], t[2]))
    wilks_clean = [t[3] for t in wilks_scored]
    wilks_out = WORK / "v3_traces" / "v3_concise_traces_debloated.jsonl"
    _write_jsonl(wilks_out, wilks_clean)
    print(f"[SFT-1a] Wilks-20 kept {len(wilks_clean)}/{len(wilks_raw)} (drops={dict(wilks_drops)})")

    # 1b. Codeforces Hard stdin (`v3_codeforces_stdin_verified.jsonl`)
    cf_raw = _read_jsonl(WORK / "v3_traces" / "v3_codeforces_stdin_verified.jsonl")
    cf_clean: list[dict[str, Any]] = []
    cf_drops = Counter()
    for r in cf_raw:
        eff = int(r.get("effort") or 75)
        if eff != 75:
            cf_drops["bad_effort"] += 1
            continue
        msgs = r["messages"]
        u = msgs[0]["content"]
        ans = str(msgs[1].get("content") or "")
        rea = str(msgs[1].get("reasoning_content") or "")
        ids, ls, _ = enc.row(u, ans, reasoning=rea, effort=75)
        hx = _row_hex(ids)
        sup_tok = len(ids) - ls
        waits = _count_waits(rea)
        drafts = _count_code_drafts(rea)
        if hx not in gval_hex and (sup_tok > 7000 or waits > 6 or drafts > 2):
            cf_drops["cf_spiral_or_rehearsal"] += 1
            continue
        cf_clean.append(r)
    cf_out = WORK / "v3_traces" / "v3_codeforces_stdin_debloated.jsonl"
    _write_jsonl(cf_out, cf_clean)
    print(f"[SFT-1b] Codeforces Hard kept {len(cf_clean)}/{len(cf_raw)} (drops={dict(cf_drops)})")

    # 1c. Multi-turn DSH+Hermes agents (`v3_dsh_hermes_agents.jsonl`)
    dh_raw = _read_jsonl(WORK / "v3_traces" / "v3_dsh_hermes_agents.jsonl")
    dh_clean: list[dict[str, Any]] = []
    dh_drops = Counter()
    for r in dh_raw:
        eff = int(r.get("effort") or 75)
        if eff != 75:
            dh_drops["bad_effort"] += 1
            continue
        enc_row = DT.conversation_row(tenc, r["messages"], tools=r.get("tools"), thinking=True, effort=75, max_tokens=28672)
        hx = _row_hex(enc_row["input_ids"])
        sup_tok = int(enc_row.get("sup_tokens", 0))
        if hx not in gval_hex and sup_tok > 6500:
            dh_drops["agent_thrashing_outlier"] += 1
            continue
        dh_clean.append(r)
    dh_out = WORK / "v3_traces" / "v3_dsh_hermes_agents_debloated.jsonl"
    _write_jsonl(dh_out, dh_clean)
    print(f"[SFT-1c] DSH+Hermes Agents kept {len(dh_clean)}/{len(dh_raw)} (drops={dict(dh_drops)})")

    # 1d. Invoke build_loopdata_v3.py with deterministic crisp LC ordering (patch shuffle preserve on LC via --n-lc-hard 190)
    out_sft_dir = WORK / "loopdata_v3_concise_agentic_v3"
    # Pre-cap LC Hard to exact top 190 crispest (+ any golden val LC rows) BEFORE build_loopdata_v3.py's rng.shuffle!
    lc_kept = 0
    wilks_pre_capped: list[dict[str, Any]] = []
    for _, sup_tok, _, r in wilks_scored:
        msgs = r["messages"]
        ids, _, _ = enc.row(msgs[0]["content"], msgs[1]["content"], reasoning=msgs[1]["reasoning_content"], effort=75)
        hx = _row_hex(ids)
        is_lc = "leetcode" in str(r.get("source") or "").lower()
        if is_lc and hx not in gval_hex:
            if lc_kept >= 190:
                continue
            lc_kept += 1
        wilks_pre_capped.append(r)
    _write_jsonl(wilks_out, wilks_pre_capped)
    print(f"[SFT-1d] Pre-selected top {lc_kept} crispest LC Hard + all clean Math/Systems -> {len(wilks_pre_capped)} rows")

    subprocess.run(
        [
            sys.executable,
            str(WORK / "scripts" / "build_loopdata_v3.py"),
            "--out", str(out_sft_dir),
            "--entries-v1", str(WORK / "entries_v1"),
            "--entries-extra", f"{WORK / 'entries_v3a'},{WORK / 'entries_v3b'},{WORK / 'entries_v3c'}",
            "--hard-traces", str(wilks_out),
            "--codeforces-stdin", str(cf_out),
            "--multifile-repo-agents", f"{WORK / 'v3_traces/v3_multifile_repo_agents.jsonl'},{dh_out}",
            "--hard-direct-multihop", str(WORK / "v3_traces/v3_hard_direct_multihop.jsonl"),
            "--long-chain-extra", "",
            "--v2-long-horizon", "",
            "--dpo-pairs-for-swap", "",
            "--n-hard", "600",
            "--n-lc-hard", "0",
            "--n-agent", "110",
            "--n-direct-multihop", "24",
            "--n-hard-direct-multihop", "24",
            "--n-stateful-direct", "24",
            "--n-direct-ret", "96",
            "--n-stock-ret", "0",
            "--n-classic-lit", "0",
            "--golden-val-jsonl", str(gval_path),
            "--max-cum-epochs", "0",
            "--planned-steps", "160",
            "--ret-frac", "0.15",
            "--overwrite",
        ],
        check=True,
    )

    # 1e. Run strict 13-gram benchmark decontamination across all 5 benchmarks (LCB, HumanEval+, MBPP+, Agentic19, DSH+Hermes-16)
    decontam_cmd = [
        sys.executable,
        str(TRAINER_ROOT / "tools" / "loop_decontam.py"),
        "--tokenizer", str(WORK / "model"),
        "--rows", str(out_sft_dir / "rows.jsonl"),
        "--keys", str(out_sft_dir / "keys_new.txt"),
        "--out-rows", str(out_sft_dir / "rows.clean.jsonl"),
        "--out-keys", str(out_sft_dir / "keys_new.clean.txt"),
        "--bench-jsonl", str(WORK / "datasets/decontam/bench_agentic35.jsonl"),
    ]
    for p in sorted((WORK / "datasets/decontam/lcb").glob("*.jsonl")):
        decontam_cmd.extend(["--lcb", str(p)])
    for p in sorted((WORK / "datasets/decontam/humanevalplus").rglob("*.parquet")):
        decontam_cmd.extend(["--humaneval", str(p)])
    for p in sorted((WORK / "datasets/decontam/mbppplus").rglob("*.parquet")):
        decontam_cmd.extend(["--mbpp", str(p)])
    subprocess.run(decontam_cmd, check=True)
    dec_rep = json.loads((out_sft_dir / "rows.clean.decontam.json").read_text())
    assert dec_rep.get("pass") is True and dec_rep.get("n_dropped", 99) == 0, f"Decontam failed: {dec_rep}"
    print(f"[SFT-1e] 13-gram Decontam PASSED: {dec_rep['n_kept']}/{dec_rep['n_in']} clean rows (0 overlap)")

    # ------------------------------------------------------------------
    # PART 2: Curated Stratified Stage-2 DPO (`v3_dpo_curated_concise.jsonl`)
    # ------------------------------------------------------------------
    rng = random.Random(2026)

    def _valid_td(d: Any) -> bool:
        return isinstance(d, dict) and bool(str(d.get("content") or "").strip()) and bool(str(d.get("reasoning_content") or d.get("reasoning") or "").strip())

    def _curate_single_think_pool(
        raw_pairs: list[dict[str, Any]],
        *,
        max_pos_sup: int,
        max_pos_waits: int,
        max_pos_drafts: int,
        min_rlp_ratio: float = 1.75,
    ) -> list[tuple[int, float, dict[str, Any]]]:
        """Return `(not_cached_count, -spread_ratio, normalized_pair)` sorted cached-first, widest-spread-first."""
        out_pool: list[tuple[int, float, dict[str, Any]]] = []
        for r in raw_pairs:
            if int(r.get("effort") or 75) != 75:
                continue
            ch = r.get("chosen")
            if not _valid_td(ch):
                continue
            prompt = r["prompt"]
            p_ans = str(ch["content"])
            p_rea = str(ch.get("reasoning_content") or ch.get("reasoning") or "")
            p_ids, p_ls, _ = enc.row(prompt, p_ans, reasoning=p_rea, effort=75)
            p_hx = _row_hex(p_ids)
            if p_hx in gval_hex or not _prompt_sig(p_ids, p_ls, enc).isdisjoint(gval_pkeys):
                continue
            p_sup = len(p_ids) - p_ls
            if p_sup < 30 or p_sup > max_pos_sup:
                continue
            if _count_waits(p_rea) > max_pos_waits or _count_code_drafts(p_rea) > max_pos_drafts:
                continue
            # Frontier proof-floor guard
            meta = r.get("meta") or {}
            wpr = float(meta.get("win_pass_rate") or meta.get("pass_rate") or 1.0)
            if wpr < 0.25 and p_sup < 220:
                continue

            rf = r.get("rejected_fail") if _valid_td(r.get("rejected_fail")) else None
            rlp = r.get("rejected_long_pass") if _valid_td(r.get("rejected_long_pass")) else None

            chosen_rj = None
            rj_kind = None
            ratio = 1.0
            # Monotonic conciseness + accuracy rule:
            # Prefer `fail` ONLY when `fail` is ALSO longer/bloated (>= 1.15x chosen); else use `long_pass` (>= min_rlp_ratio)!
            if rf is not None:
                rf_ans = str(rf["content"])
                rf_rea = str(rf.get("reasoning_content") or rf.get("reasoning") or "")
                n_ids, n_ls, _ = enc.row(prompt, rf_ans, reasoning=rf_rea, effort=75)
                n_sup = len(n_ids) - n_ls
                if len(n_ids) - 1 <= 28672 and n_sup >= int(1.15 * p_sup):
                    chosen_rj = {"content": rf_ans, "reasoning_content": rf_rea}
                    rj_kind = "fail"
                    ratio = n_sup / max(1, p_sup)
                    n_hx = _row_hex(n_ids)

            if chosen_rj is None and rlp is not None:
                rlp_ans = str(rlp["content"])
                rlp_rea = str(rlp.get("reasoning_content") or rlp.get("reasoning") or "")
                n_ids, n_ls, _ = enc.row(prompt, rlp_ans, reasoning=rlp_rea, effort=75)
                n_sup = len(n_ids) - n_ls
                if len(n_ids) - 1 <= 28672 and n_sup >= min_rlp_ratio * p_sup:
                    chosen_rj = {"content": rlp_ans, "reasoning_content": rlp_rea}
                    rj_kind = "long_pass"
                    ratio = n_sup / max(1, p_sup)
                    n_hx = _row_hex(n_ids)

            if chosen_rj is None:
                continue

            miss_cnt = (0 if p_hx in cached_hex else 1) + (0 if n_hx in cached_hex else 1)
            norm_rec: dict[str, Any] = {
                "id": r.get("id"),
                "source": r.get("source") or "v3_dpo",
                "effort": 75,
                "prompt": prompt,
                "chosen": {"content": p_ans, "reasoning_content": p_rea},
            }
            if rj_kind == "fail":
                norm_rec["rejected_fail"] = chosen_rj
            else:
                norm_rec["rejected_long_pass"] = chosen_rj
            out_pool.append((miss_cnt, -ratio, norm_rec))

        out_pool.sort(key=lambda t: (t[0], t[1]))
        return out_pool

    wilks_dpo_raw = _read_jsonl(WORK / "v3_traces" / "v3_dpo_pairs.jsonl")
    math_raw = [r for r in wilks_dpo_raw if "math" in str(r.get("source") or "").lower() and "gamedev" not in str(r.get("source") or "").lower() and "cpp" not in str(r.get("source") or "").lower()]
    lc_raw = [r for r in wilks_dpo_raw if "leetcode" in str(r.get("source") or "").lower()]
    sys_raw = [r for r in wilks_dpo_raw if r not in math_raw and r not in lc_raw]

    math_pool = _curate_single_think_pool(math_raw, max_pos_sup=4000, max_pos_waits=5, max_pos_drafts=2, min_rlp_ratio=1.75)
    lc_pool = _curate_single_think_pool(lc_raw, max_pos_sup=4000, max_pos_waits=5, max_pos_drafts=2, min_rlp_ratio=1.85)
    sys_pool = _curate_single_think_pool(sys_raw, max_pos_sup=5000, max_pos_waits=6, max_pos_drafts=2, min_rlp_ratio=1.60)
    cf_dpo_pool = _curate_single_think_pool(
        _read_jsonl(WORK / "v3_traces" / "v3_codeforces_stdin_dpo.jsonl"),
        max_pos_sup=6500, max_pos_waits=6, max_pos_drafts=2, min_rlp_ratio=1.75,
    )

    curated_dpo: list[dict[str, Any]] = []
    curated_dpo.extend(t[2] for t in math_pool[:72])
    curated_dpo.extend(t[2] for t in lc_pool[:72])
    curated_dpo.extend(t[2] for t in sys_pool[:24])
    curated_dpo.extend(t[2] for t in cf_dpo_pool)  # all ~18 clean CF Hard pairs!

    # Multi-turn DSH+Hermes DPO pairs (`pos_sup <= 5500`, Golden-Val excluded)
    dh_dpo_kept = 0
    for r in _read_jsonl(WORK / "v3_traces" / "v3_dsh_hermes_dpo_pairs.jsonl"):
        if int(r.get("effort") or 75) != 75:
            continue
        pos_raw = DT.conversation_row(tenc, r["chosen_messages"], tools=r.get("tools"), thinking=True, effort=75, max_tokens=28672)
        neg_raw = DT.conversation_row(tenc, r["rejected_messages"], tools=r.get("tools"), thinking=True, effort=75, max_tokens=28672)
        if pos_raw.get("truncated") or neg_raw.get("truncated"):
            continue
        p_hx = _row_hex(pos_raw["input_ids"])
        if p_hx in gval_hex or not _prompt_sig(pos_raw["input_ids"], int(pos_raw["loss_start"]), enc).isdisjoint(gval_pkeys):
            continue
        if int(pos_raw.get("sup_tokens", 0)) > 5500:
            continue
        curated_dpo.append(r)
        dh_dpo_kept += 1

    # Hard Direct Multi-Hop DPO pairs (`thinking=False`, Golden-Val excluded)
    dir_dpo_kept = 0
    for r in _read_jsonl(WORK / "v3_traces" / "v3_hard_direct_multihop_dpo.jsonl"):
        prompt = r["prompt"]
        ch = r.get("chosen")
        rj = r.get("rejected_fail") or r.get("rejected_long_pass") or r.get("rejected")
        pos_c = str(ch.get("content") if isinstance(ch, dict) else ch or "")
        neg_c = str(rj.get("content") if isinstance(rj, dict) else rj or "")
        if not pos_c.strip() or not neg_c.strip():
            continue
        p_ids, p_ls, _ = enc.row(prompt, pos_c, reasoning=None, effort=None)
        p_hx = _row_hex(p_ids)
        if p_hx in gval_hex or not _prompt_sig(p_ids, p_ls, enc).isdisjoint(gval_pkeys):
            continue
        curated_dpo.append(r)
        dir_dpo_kept += 1

    rng.shuffle(curated_dpo)
    dpo_out = WORK / "v3_traces" / "v3_dpo_curated_concise.jsonl"
    _write_jsonl(dpo_out, curated_dpo)
    print(
        f"[DPO-2] Wrote {len(curated_dpo)} curated pairs -> {dpo_out} "
        f"(math={min(72, len(math_pool))}, lc={min(72, len(lc_pool))}, sys={min(24, len(sys_pool))}, "
        f"cf={len(cf_dpo_pool)}, dsh_hermes={dh_dpo_kept}, direct_mh={dir_dpo_kept})"
    )

    # Export missing DPO entries NPZ via loop_dpo_train.py --export-missing-npz
    dpo_missing_npz = out_sft_dir / "dpo_missing.npz"
    subprocess.run(
        [
            sys.executable,
            str(WORK / "scripts" / "loop_dpo_train.py"),
            "--pack", str(WORK / "model"),
            "--entries", ",".join(str(p) for p in entry_roots),
            "--dpo-pairs", str(dpo_out),
            "--init-ckpt", "/tmp/unused",
            "--out", "/tmp/unused",
            "--prefer-fail",
            "--export-missing-npz", str(dpo_missing_npz),
        ],
        check=True,
    )

    # ------------------------------------------------------------------
    # PART 3: Merge SFT `rows_new.npz` + DPO `dpo_missing.npz` (deduped by tokens_hex!)
    # ------------------------------------------------------------------
    sft_npz = np.load(out_sft_dir / "rows_new.npz")
    dpo_npz = np.load(dpo_missing_npz)
    merged: dict[str, np.ndarray] = {}
    seen_arr_hex: set[str] = set()
    for src_npz in (sft_npz, dpo_npz):
        for k in src_npz.files:
            arr = np.asarray(src_npz[k], dtype=np.int64)
            ahx = arr.astype("<i8").tobytes().hex()
            if ahx not in seen_arr_hex and ahx not in cached_hex:
                seen_arr_hex.add(ahx)
                merged[k if k not in merged else f"dup_{len(merged)}_{k}"] = arr

    combined_npz_path = out_sft_dir / "entries_v3d_combined.npz"
    np.savez(combined_npz_path, **merged)
    tot_new_tok = sum(len(v) for v in merged.values())
    est_gb = round(tot_new_tok * DT.ENTRY_BYTES_PER_TOKEN / 1e9, 1)
    print(
        f"[CACHE-3] Unified entries_v3d_combined.npz: {len(merged)} unique sequences "
        f"(sft_new={len(sft_npz.files)}, dpo_new={len(dpo_npz.files)}), "
        f"total_tokens={tot_new_tok:,d} (~{est_gb} GB)"
    )


if __name__ == "__main__":
    main()
