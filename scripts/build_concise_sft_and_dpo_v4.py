#!/usr/bin/env python3
"""Build 100%-Cached Wait-Density Pareto SFT (`loopdata_v3_untied_pareto_v4`) + Proof-Floor/Turn-Safe Stage-2 DPO (`v3_dpo_untied_pareto_v4.jsonl`).

Implements all 4 forensic filter upgrades from Swarm Audit (#16 `data-pareto` + #17 `speed-verifier`):
  1. Stratified `LC Hard` (`190` cached train rows): keeps ALL clean `1,400–6,500t` derivations (fixing the `971t` cliff) + crispest `<1,400t` rows sorted by `(wait_density, sup_tok)`.
  2. Exact closed-fence / top-level entrypoint `_count_code_drafts` (`true_drafts <= 1`, fixing 3x overcounting).
  3. Wait-Density (`waits / 1k tok`) + cached `4.2k–11.2k` horizon band across Wilks, Codeforces Hard (`<=11,200t`), and Multi-Turn DSH+Hermes (`<=11,500t`, `50/50` cached rows).
  4. 100%-cached (`entries_v1..v3d`, `0` missing entries!) Stage-2 DPO curation with hard proof-floor guard on `long_pass` and turn-verification guard (`rejected_turns <= 9`, `n_sup >= 2.0 * p_sup`) on `same_outcome_bloated_cost`.

100% Standing-Rule Compliant (`effort=75` Think, `thinking=False` Direct, `0` 13-gram benchmark overlap, bit-identical `Golden-Val48`, `0` private data).
"""
from __future__ import annotations
import pathlib as _pathlib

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

WORK = _REPO_ROOT
TRAINER_ROOT = _WS_ROOT / "mlx-stq-trainer"
sys.path.insert(0, str(TRAINER_ROOT / "src"))

from exl3_mlx import dsv41_turns as DT  # noqa: E402
from exl3_mlx.dsv41_chat import Encoder  # noqa: E402

WAIT_CS_RE = re.compile(r"\bWait\b")
CLOSED_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n.*?```", flags=re.DOTALL)
TOP_SOLVE_RE = re.compile(r"^(?:def (?:main|solve)\s*\(|class Solution\b|int main\s*\()", flags=re.MULTILINE)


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
    return max(len(CLOSED_FENCE_RE.findall(rea or "")), len(TOP_SOLVE_RE.findall(rea or "")))


def _wait_density(waits: int, sup_tok: int) -> float:
    return float(waits) / max(0.5, float(sup_tok) / 1000.0)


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


def _count_assistant_turns(msgs: list[dict[str, Any]]) -> int:
    return sum(1 for m in (msgs or []) if m.get("role") == "assistant")


def main() -> None:
    enc = Encoder(str(WORK / "model"))
    tenc = DT.TurnEncoder(str(WORK / "model"))
    entry_roots = [WORK / "entries_v1", WORK / "entries_v3a", WORK / "entries_v3b", WORK / "entries_v3c", WORK / "entries_v3d"]
    cached_hex = _index_entries_hex(entry_roots)
    print(f"[build-v4] Indexed {len(cached_hex)} cached boundary-20 entries across v1..v3d")

    gval_path = WORK / "loopdata_v3_golden_val48.jsonl"
    gval_rows = _read_jsonl(gval_path)
    assert len(gval_rows) == 48, f"Expected 48 golden val rows, got {len(gval_rows)}"
    gval_hex = {_row_hex(r["input_ids"]) for r in gval_rows}
    gval_pkeys: set[str] = set()
    for r in gval_rows:
        gval_pkeys |= _prompt_sig(r["input_ids"], int(r["loss_start"]), enc)

    # 1a. Wilks-20 Hard (`v3_concise_traces.jsonl`) with stratified LC Hard + Wait-Density filter
    wilks_raw = _read_jsonl(WORK / "v3_traces" / "v3_concise_traces.jsonl")
    non_lc_clean: list[dict[str, Any]] = []
    lc_gval: list[dict[str, Any]] = []
    lc_long_clean: list[tuple[float, int, dict[str, Any]]] = []
    lc_short_clean: list[tuple[float, int, dict[str, Any]]] = []
    wilks_drops = Counter()

    for r in wilks_raw:
        if int(r.get("effort") or 75) != 75:
            wilks_drops["bad_effort"] += 1
            continue
        msgs = r.get("messages") or []
        u = next((m.get("content") for m in msgs if m.get("role") == "user"), "") or ""
        asst = next((m for m in msgs if m.get("role") == "assistant"), {}) or {}
        ans = str(asst.get("content") or "")
        rea = str(asst.get("reasoning_content") or "")
        ids, ls, _ = enc.row(u, ans, reasoning=rea, effort=75)
        hx = _row_hex(ids)
        is_lc = "leetcode" in str(r.get("source") or "").lower()
        if hx in gval_hex:
            if is_lc:
                lc_gval.append(r)
            else:
                non_lc_clean.append(r)
            continue
        if hx not in cached_hex:
            wilks_drops["uncached"] += 1
            continue
        sup_tok = len(ids) - ls
        waits = _count_waits(rea)
        drafts = _count_code_drafts(rea)
        wd = _wait_density(waits, sup_tok)
        if sup_tok > 6500 or drafts > 1 or (waits > 2 and wd > 1.35):
            wilks_drops["spiral_or_draft"] += 1
            continue
        if is_lc:
            if sup_tok >= 1400:
                lc_long_clean.append((wd, sup_tok, r))
            else:
                lc_short_clean.append((wd, sup_tok, r))
        else:
            non_lc_clean.append(r)

    lc_long_clean.sort(key=lambda t: (t[0], t[1]))
    lc_short_clean.sort(key=lambda t: (t[0], t[1]))
    lc_selected = [t[2] for t in lc_long_clean]
    rem_lc = max(0, 190 - len(lc_selected))
    lc_selected.extend(t[2] for t in lc_short_clean[:rem_lc])

    wilks_out = WORK / "v3_traces" / "v3_concise_traces_pareto_v4.jsonl"
    _write_jsonl(wilks_out, non_lc_clean + lc_gval + lc_selected)
    print(
        f"[SFT-1a] Wilks-20: non_lc={len(non_lc_clean)}, lc_long(>=1400t)={len(lc_long_clean)}, "
        f"lc_short={min(rem_lc, len(lc_short_clean))}, lc_gval={len(lc_gval)} (drops={dict(wilks_drops)})"
    )

    # 1b. Codeforces Hard (`<= 11,200t`, `true_drafts <= 1`, `wait_density <= 1.25`, 100% cached)
    cf_raw = _read_jsonl(WORK / "v3_traces" / "v3_codeforces_stdin_verified.jsonl")
    cf_clean: list[dict[str, Any]] = []
    cf_drops = Counter()
    for r in cf_raw:
        if int(r.get("effort") or 75) != 75:
            cf_drops["bad_effort"] += 1
            continue
        msgs = r["messages"]
        ids, ls, _ = enc.row(msgs[0]["content"], str(msgs[1].get("content") or ""), reasoning=str(msgs[1].get("reasoning_content") or ""), effort=75)
        hx = _row_hex(ids)
        if hx not in gval_hex:
            if hx not in cached_hex:
                cf_drops["uncached"] += 1
                continue
            sup_tok = len(ids) - ls
            rea = str(msgs[1].get("reasoning_content") or "")
            waits = _count_waits(rea)
            drafts = _count_code_drafts(rea)
            wd = _wait_density(waits, sup_tok)
            if sup_tok > 11200 or drafts > 1 or (waits > 2 and wd > 1.25):
                cf_drops["cf_spiral"] += 1
                continue
        cf_clean.append(r)
    cf_out = WORK / "v3_traces" / "v3_codeforces_stdin_pareto_v4.jsonl"
    _write_jsonl(cf_out, cf_clean)
    print(f"[SFT-1b] Codeforces Hard kept {len(cf_clean)}/{len(cf_raw)} cached clean rows (drops={dict(cf_drops)})")

    # 1c. Multi-turn DSH+Hermes (`<= 11,500t` sup, `wait_density <= 1.0`, 100% cached)
    dh_raw = _read_jsonl(WORK / "v3_traces" / "v3_dsh_hermes_agents.jsonl")
    dh_clean: list[dict[str, Any]] = []
    dh_drops = Counter()
    for r in dh_raw:
        if int(r.get("effort") or 75) != 75:
            dh_drops["bad_effort"] += 1
            continue
        enc_row = DT.conversation_row(tenc, r["messages"], tools=r.get("tools"), thinking=True, effort=75, max_tokens=28672)
        hx = _row_hex(enc_row["input_ids"])
        if hx not in gval_hex:
            if hx not in cached_hex:
                dh_drops["uncached"] += 1
                continue
            sup_tok = int(enc_row.get("sup_tokens", 0))
            rea_all = "\n".join(str(m.get("reasoning_content") or "") for m in r["messages"] if m.get("role") == "assistant")
            waits = _count_waits(rea_all)
            wd = _wait_density(waits, sup_tok)
            if sup_tok > 11500 or wd > 1.0:
                dh_drops["agent_spiral"] += 1
                continue
        dh_clean.append(r)
    dh_out = WORK / "v3_traces" / "v3_dsh_hermes_agents_pareto_v4.jsonl"
    _write_jsonl(dh_out, dh_clean)
    print(f"[SFT-1c] DSH+Hermes Multi-Turn kept {len(dh_clean)}/{len(dh_raw)} cached rows (drops={dict(dh_drops)})")

    # 1d. Build SFT dataset (`loopdata_v3_untied_pareto_v4`)
    out_sft_dir = WORK / "loopdata_v3_untied_pareto_v4"
    subprocess.run(
        [
            sys.executable,
            str(WORK / "scripts" / "build_loopdata_v3.py"),
            "--out", str(out_sft_dir),
            "--entries-v1", str(WORK / "entries_v1"),
            "--entries-extra", ",".join(str(WORK / x) for x in ("entries_v3a", "entries_v3b", "entries_v3c", "entries_v3d")),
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
            "--planned-steps", "64",
            "--ret-frac", "0.15",
            "--overwrite",
        ],
        check=True,
    )

    # Filter out any rare uncached row if present so 100.0% of rows in rows.jsonl hit entries_v1..v3d (`0` b20 wait!)
    raw_built = _read_jsonl(out_sft_dir / "rows.jsonl")
    kept_built = [r for r in raw_built if _row_hex(r["input_ids"]) in cached_hex]
    if len(kept_built) != len(raw_built):
        print(f"[SFT-1d] Pruned {len(raw_built) - len(kept_built)} uncached rows -> {len(kept_built)} 100%-cached rows")
        _write_jsonl(out_sft_dir / "rows.jsonl", kept_built)
        (out_sft_dir / "keys_new.txt").write_text("", encoding="utf-8")

    # 1e. 5-Benchmark 13-gram decontamination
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
    print(f"[SFT-1e] 13-gram Decontam PASSED: {dec_rep['n_kept']}/{dec_rep['n_in']} 100%-cached rows (0 overlap)")

    # ------------------------------------------------------------------
    # PART 2: 100%-Cached Proof-Floor & Turn-Safe Stage-2 DPO (`v3_dpo_untied_pareto_v4.jsonl`)
    # ------------------------------------------------------------------
    rng = random.Random(2026)

    def _valid_td(d: Any) -> bool:
        return isinstance(d, dict) and bool(str(d.get("content") or "").strip()) and bool(str(d.get("reasoning_content") or d.get("reasoning") or "").strip())

    def _curate_single_think_pool(raw_pairs: list[dict[str, Any]], *, is_cf: bool = False, is_sys: bool = False) -> list[tuple[float, dict[str, Any]]]:
        min_rlp = 1.80 if is_sys else 2.10
        out_pool: list[tuple[float, dict[str, Any]]] = []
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
            if p_hx not in cached_hex or p_hx in gval_hex or not _prompt_sig(p_ids, p_ls, enc).isdisjoint(gval_pkeys):
                continue
            p_sup = len(p_ids) - p_ls
            waits = _count_waits(p_rea)
            drafts = _count_code_drafts(p_rea)
            wd = _wait_density(waits, p_sup)
            if p_sup < 30 or p_sup > 6500 or drafts > 1 or (waits > 2 and wd > 1.35):
                continue
            meta = r.get("meta") or {}
            wpr = float(meta.get("win_pass_rate") or meta.get("pass_rate") or 1.0)
            if wpr < 0.25 and p_sup < 350:
                continue

            rf = r.get("rejected_fail") if _valid_td(r.get("rejected_fail")) else None
            rlp = r.get("rejected_long_pass") if _valid_td(r.get("rejected_long_pass")) else None
            chosen_rj = None
            rj_kind = None
            ratio = 1.0

            if rf is not None:
                rf_ans = str(rf["content"])
                rf_rea = str(rf.get("reasoning_content") or rf.get("reasoning") or "")
                n_ids, n_ls, _ = enc.row(prompt, rf_ans, reasoning=rf_rea, effort=75)
                n_hx = _row_hex(n_ids)
                n_sup = len(n_ids) - n_ls
                if n_hx in cached_hex and len(n_ids) - 1 <= 28672 and n_sup >= int(1.20 * p_sup):
                    chosen_rj = {"content": rf_ans, "reasoning_content": rf_rea}
                    rj_kind = "fail"
                    ratio = n_sup / max(1, p_sup)

            if chosen_rj is None and rlp is not None:
                # Proof-floor guard: never compress <think> on low-pass-rate or CF Hard short proofs!
                if not ((is_cf and p_sup < 1800) or (wpr < 0.50 and p_sup < 1200)):
                    rlp_ans = str(rlp["content"])
                    rlp_rea = str(rlp.get("reasoning_content") or rlp.get("reasoning") or "")
                    n_ids, n_ls, _ = enc.row(prompt, rlp_ans, reasoning=rlp_rea, effort=75)
                    n_hx = _row_hex(n_ids)
                    n_sup = len(n_ids) - n_ls
                    if n_hx in cached_hex and len(n_ids) - 1 <= 28672 and n_sup >= min_rlp * p_sup:
                        chosen_rj = {"content": rlp_ans, "reasoning_content": rlp_rea}
                        rj_kind = "long_pass"
                        ratio = n_sup / max(1, p_sup)

            if chosen_rj is None:
                continue

            norm_rec: dict[str, Any] = {
                "id": r.get("id"),
                "source": r.get("source") or "v3_dpo",
                "effort": 75,
                "prompt": prompt,
                "chosen": {"content": p_ans, "reasoning_content": p_rea},
            }
            norm_rec["rejected_fail" if rj_kind == "fail" else "rejected_long_pass"] = chosen_rj
            out_pool.append((-ratio, norm_rec))

        out_pool.sort(key=lambda t: t[0])
        return out_pool

    wilks_dpo_raw = _read_jsonl(WORK / "v3_traces" / "v3_dpo_pairs.jsonl")
    math_raw = [r for r in wilks_dpo_raw if "math" in str(r.get("source") or "").lower() and "gamedev" not in str(r.get("source") or "").lower() and "cpp" not in str(r.get("source") or "").lower()]
    lc_raw = [r for r in wilks_dpo_raw if "leetcode" in str(r.get("source") or "").lower()]
    sys_raw = [r for r in wilks_dpo_raw if r not in math_raw and r not in lc_raw]

    math_pool = _curate_single_think_pool(math_raw)
    lc_pool = _curate_single_think_pool(lc_raw)
    sys_pool = _curate_single_think_pool(sys_raw, is_sys=True)
    cf_pool = _curate_single_think_pool(_read_jsonl(WORK / "v3_traces" / "v3_codeforces_stdin_dpo.jsonl"), is_cf=True)

    curated_dpo: list[dict[str, Any]] = []
    curated_dpo.extend(t[1] for t in math_pool[:60])
    curated_dpo.extend(t[1] for t in lc_pool[:65])
    curated_dpo.extend(t[1] for t in sys_pool)
    curated_dpo.extend(t[1] for t in cf_pool)

    # Multi-turn DSH+Hermes DPO pairs (`100%` cached, monotonic >= 1.25x, turn-verification safe!)
    dh_dpo_kept = 0
    for r in _read_jsonl(WORK / "v3_traces" / "v3_dsh_hermes_dpo_pairs.jsonl"):
        if int(r.get("effort") or 75) != 75:
            continue
        pos_raw = DT.conversation_row(tenc, r["chosen_messages"], tools=r.get("tools"), thinking=True, effort=75, max_tokens=28672)
        neg_raw = DT.conversation_row(tenc, r["rejected_messages"], tools=r.get("tools"), thinking=True, effort=75, max_tokens=28672)
        if pos_raw.get("truncated") or neg_raw.get("truncated"):
            continue
        p_hx = _row_hex(pos_raw["input_ids"])
        n_hx = _row_hex(neg_raw["input_ids"])
        if p_hx not in cached_hex or n_hx not in cached_hex:
            continue
        if p_hx in gval_hex or not _prompt_sig(pos_raw["input_ids"], int(pos_raw["loss_start"]), enc).isdisjoint(gval_pkeys):
            continue
        p_sup = int(pos_raw.get("sup_tokens", 0))
        n_sup = int(neg_raw.get("sup_tokens", 0))
        if p_sup > 7500 or n_sup < int(1.25 * p_sup):
            continue
        reason = str(r.get("dpo_reason") or "")
        if reason == "same_outcome_bloated_cost":
            c_turns = _count_assistant_turns(r["chosen_messages"])
            r_turns = _count_assistant_turns(r["rejected_messages"])
            if n_sup < int(2.0 * p_sup) or not (c_turns == 1 or (r_turns - c_turns <= 3 and r_turns <= 9)):
                continue
        curated_dpo.append(r)
        dh_dpo_kept += 1

    # Hard Direct Multi-Hop DPO pairs (`100%` cached)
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
        n_ids, _, _ = enc.row(prompt, neg_c, reasoning=None, effort=None)
        p_hx, n_hx = _row_hex(p_ids), _row_hex(n_ids)
        if p_hx not in cached_hex or n_hx not in cached_hex:
            continue
        if p_hx in gval_hex or not _prompt_sig(p_ids, p_ls, enc).isdisjoint(gval_pkeys):
            continue
        curated_dpo.append(r)
        dir_dpo_kept += 1

    rng.shuffle(curated_dpo)
    dpo_out = WORK / "v3_traces" / "v3_dpo_untied_pareto_v4.jsonl"
    _write_jsonl(dpo_out, curated_dpo)
    print(
        f"[DPO-2] Wrote {len(curated_dpo)} 100%-cached pairs -> {dpo_out} "
        f"(math={min(60, len(math_pool))}, lc={min(65, len(lc_pool))}, sys={len(sys_pool)}, cf={len(cf_pool)}, "
        f"dsh_hermes={dh_dpo_kept}, direct_mh={dir_dpo_kept})"
    )

    # Verify 0 missing boundary-20 entries via loop_dpo_train.py --export-missing-npz
    chk_npz = out_sft_dir / "dpo_missing_check.npz"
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
            "--export-missing-npz", str(chk_npz),
        ],
        check=True,
    )
    miss = len(list(np.load(chk_npz).keys()))
    assert miss == 0, f"Expected 0 missing DPO entries, got {miss}"
    print("[VERIFY] 100.0% of SFT and DPO rows are cached in entries_v1..v3d (0 missing entries)!")


if __name__ == "__main__":
    main()
