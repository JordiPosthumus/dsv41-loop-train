#!/usr/bin/env python3
"""Standalone On-Policy Multi-Turn & Single-Turn Length-Normalized DPO + RPO + KL Polish for Looped DeepSeek-V4.1.

Zero edits to upstream `jasontitus/mlx-stq-trainer`: imports `LoopModel`, `head_ce_kl`,
`teacher_topk`, `dsv41_turns.TurnEncoder`, and `clip_and_adam_groups` directly and resumes from any
trained SFT checkpoint.

Upgraded for Phase 3 Multi-Turn Efficient Agenticism:
  1. 3-Schema Support with ZERO Silent Drops:
     - Multi-turn agent pairs (`chosen_messages` + `rejected_messages`, optional `tools`): encoded via
       `exl3_mlx.dsv41_turns.conversation_row` at native High (`effort=75`), preserving raw un-stripped
       `reasoning_content` and exact `loss_mask` (strictly ZERO weight on `<tool_result>` / `<|User|>` tokens!).
     - Single-turn Direct pairs (`mode == "direct"`): encoded with `thinking=False, effort=None`.
     - Single-turn Thinking pairs (`chosen` + `rejected_fail`/`rejected_long_pass`/`rejected`): strictly
       enforces Standing Rule `effort == 75` and preserves raw un-stripped `reasoning_content` & `content`.
     - Explicit `Counter` accounting asserting `ready + uncached + sum(dropped.values()) == raw_total`.
  2. Strict `loss_mask` Discipline in `_mean_logp`, `_pair_grads`, AND Sparse Top-K KL Anchor:
     - Tool outputs, user messages, and inter-turn template tokens receive strictly `0.0` CE/DPO/RPO/KL weight.
  3. Full Optimizer, Cache & Epoch Parity:
     - Supports `--tie-stream-gates`, `--gm-lr-mult`, `--low-mem`, `EXL3_STEM_CACHE_GB`, Golden Val exclusion,
       and epoch-shuffled permutation cursors (no random-with-replacement over-sampling).

Exact objective on each prompt-matched (chosen y+, rejected y-) pair at depth T in {2..max_train_passes}:
    delta_pos = mean_{t in M+} [ log pi_theta(y+_t | x) - log pi_ref(y+_t | x) ]
    delta_neg = mean_{t in M-} [ log pi_theta(y-_t | x) - log pi_ref(y-_t | x) ]
    margin    = delta_pos - delta_neg
    L_dpo     = -log sigmoid(beta * margin)
    L_total   = L_dpo + lam_rpo * NLL_{M+}(y+) + 0.5 * lam_kl * (KL_{M+}(y+) + KL_{M-}(y-))

License: MIT.
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

TRAINER_SRC = Path(str(_WS_ROOT / "mlx-stq-trainer/src"))
sys.path.insert(0, str(TRAINER_SRC))

from exl3_mlx import dsv41_turns as DT  # noqa: E402
from exl3_mlx.dsv41_chat import Encoder  # noqa: E402


def _check_row_pure(r: dict[str, Any]) -> None:
    """Pure-Python equivalent of `loop_sft.check_row` so tokenization/export works without Metal."""
    m = r.get("loss_mask")
    if m is None:
        return
    ids, ls = r["input_ids"], int(r["loss_start"])
    if len(m) != len(ids) or not 1 <= ls < len(ids) or any(m[:ls]) or not any(m[ls:]):
        raise ValueError(f"row {r.get('id')}: loss_mask does not fit input_ids / loss_start")
    for a, b in r.get("think_spans") or []:
        if not ls <= int(a) <= int(b) < len(ids):
            raise ValueError(f"row {r.get('id')}: think span {[a, b]} outside [{ls}, {len(ids)})")


def _index_entries_pure(roots: list[Path]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for ej in root.rglob("entry.json"):
            try:
                th = (json.loads(ej.read_text(encoding="utf-8")).get("key") or {}).get("tokens_hex")
                if th and th not in out:
                    out[th] = ej.parent
            except Exception:
                pass
    return out


@dataclass
class DPOConfig:
    steps: int = 80
    pairs_per_step: int = 2
    max_train_passes: int = 3
    t2_prob: float = 0.65
    beta: float = 2.0        # length-normalized DPO temperature (SimPO/RPO range: 1.5 - 3.0)
    lam_rpo: float = 0.25    # chosen NLL anchor preventing chosen-prob collapse
    lam_kl: float = 0.20     # sparse top-k KL anchor to Stock T=1
    kl_window: int = 128
    kl_stride: int = 0
    kl_topk: int = 128
    lr: float = 2e-5
    gate_lr_mult: float = 10.0
    gm_lr_mult: float = 10.0
    lora_lr: float = 1e-5
    tie_stream_gates: bool = False
    control: bool = False
    turn_norm_dsml: bool = False
    wd: float = 0.01
    warmup_frac: float = 0.10
    min_lr_ratio: float = 0.10
    clip: float = 1.0
    scale: float = 2.0
    seed: int = 0
    ckpt_every: int = 20


def _sup_mask_for_row(row: dict[str, Any]) -> np.ndarray:
    """Return float32 mask of length `len(ids) - ls` over target tokens `ids[ls:]`."""
    ids, ls = row["input_ids"], int(row["loss_start"])
    n = len(ids) - ls
    lm = row.get("loss_mask")
    if lm is None:
        return np.ones(n, dtype=np.float32)
    return np.asarray(lm[ls:], dtype=np.float32)


def _mean_logp_masked(
    model: Any,
    h: Any,
    pre: Any,
    ids: list[int],
    ls: int,
    sup_mask_rel: np.ndarray,
    chunk: int = 32,
) -> float:
    """Exact mean log-probability over relative mask `sup_mask_rel` (`len == len(ids) - ls`)."""
    import mlx.core as mx
    from exl3_mlx import loop as LP
    s = len(ids) - 1
    n = s - ls + 1
    hidden = LP.final_collapse(h, pre, model.norm, model.cfg["rms_norm_eps"])
    rows = hidden[ls - 1 : s]
    tgt = np.asarray(ids[ls:], np.int32)
    mask = np.asarray(sup_mask_rel, np.float32)
    denom = max(1.0, float(mask.sum()))
    lp_sum = 0.0
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        m_c = mask[c0:c1]
        if not np.any(m_c):
            continue
        x = rows[c0:c1]
        t_c = mx.array(tgt[c0:c1])
        lg = LP._logits(x, model.head)
        lse = mx.logsumexp(lg, axis=-1)
        lp_t = mx.take_along_axis(lg, t_c[:, None], axis=-1)[:, 0] - lse
        val = mx.sum(lp_t * mx.array(m_c))
        mx.eval(val)
        lp_sum += float(val.item())
    return lp_sum / denom


def _normalize_contiguous_turn_spans(mask: np.ndarray) -> np.ndarray:
    """Reweight each contiguous `> 0` assistant turn span `S_u` (`u = 1..U`) by `bar_L / |S_u|`
    so every assistant turn contributes exact `1/U` weight to the DPO margin and gradient while
    preserving `mask.sum()` (`0-ULP` identity when `U <= 1`)."""
    out = mask.astype(np.float32, copy=True)
    pos_idx = np.flatnonzero(out > 0.0)
    if len(pos_idx) == 0:
        return out
    splits = np.where(np.diff(pos_idx) > 1)[0] + 1
    groups = np.split(pos_idx, splits)
    if len(groups) <= 1:
        return out
    sums = [float(out[g].sum()) for g in groups]
    bar_l = sum(sums) / float(len(groups))
    for g, lu in zip(groups, sums):
        if lu > 0.0:
            out[g] *= np.float32(bar_l / lu)
    return out


def _dpo_margin_masks(
    pos_row: dict[str, Any],
    neg_row: dict[str, Any],
    *,
    turn_norm_dsml: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(m_dpo_pos, m_dpo_neg, m_rpo_pos)` over `ids[ls:]`:
    1. Zeros out any exact shared prefix between `pos` and `neg` completions so shared tokens never receive
       length-inversion `(1/N_+ - 1/N_-)` gradients.
    2. On single-turn `long_pass` pairs (where `rejected_long_pass` has verified passing code!), restricts
       `m_dpo_pos` and `m_dpo_neg` strictly to `<think>...</think>` so negative gradients NEVER unlearn verified code,
       while `m_rpo_pos` continues supervising the full chosen response (`<think>` + code/answer).
    3. When `turn_norm_dsml=True` (`TB-GAE` Turn-Boundary Skip-Observation credit from `Terminal-RSI` arXiv:2610.22192),
       multi-turn `<|DSML|>` pairs (excluding `same_outcome_bloated_cost` and pure `<think>` spirals) mask `<think>` in
       the DPO margin (when `>= 8` post-think action tokens remain on both sides; `m_rpo_pos` keeps full supervision)
       and normalize each contiguous assistant turn span to equal `1/U` weight so long final patch/report turns never
       drown out early Turn-1/Turn-2 inspection and tool-ordering decisions.
    """
    m_pos = _sup_mask_for_row(pos_row).copy()
    m_neg = _sup_mask_for_row(neg_row).copy()
    m_rpo_pos = m_pos.copy()

    pos_ids, pos_ls = pos_row["input_ids"], int(pos_row["loss_start"])
    neg_ids, neg_ls = neg_row["input_ids"], int(neg_row["loss_start"])
    contrast = str(neg_row.get("dpo_contrast") or "")

    # Restrict DPO contrast to <think>...</think> on single-turn verified long_pass AND multi-turn same_outcome_bloated_cost
    # pairs so brevity gradients never unlearn valid <|DSML|> tool calls, while keeping full tool-call contrast on
    # same_outcome_process_errors / causal-batching protocol errors and verify_fail pairs!
    if contrast == "long_pass":
        p_te = pos_row.get("think_end")
        n_te = neg_row.get("think_end")
        if p_te is not None and n_te is not None and int(p_te) >= pos_ls and int(n_te) >= neg_ls:
            m_pos[int(p_te) - pos_ls + 1 :] = 0.0
            m_neg[int(n_te) - neg_ls + 1 :] = 0.0
    elif contrast == "same_outcome_bloated_cost":
        p_spans = pos_row.get("think_spans") or []
        n_spans = neg_row.get("think_spans") or []
        if p_spans and n_spans:
            pm_think = np.zeros_like(m_pos)
            for a, b in p_spans:
                pm_think[max(0, int(a) - pos_ls) : max(0, int(b) - pos_ls + 1)] = 1.0
            nm_think = np.zeros_like(m_neg)
            for a, b in n_spans:
                nm_think[max(0, int(a) - neg_ls) : max(0, int(b) - neg_ls + 1)] = 1.0
            if (m_pos * pm_think).sum() >= 1.0 and (m_neg * nm_think).sum() >= 1.0:
                m_pos *= pm_think
                m_neg *= nm_think

    # Zero exact shared completion prefix when prompts match
    if pos_ls == neg_ls and pos_ids[:pos_ls] == neg_ids[:neg_ls]:
        p_tail = pos_ids[pos_ls:]
        n_tail = neg_ids[neg_ls:]
        cp = 0
        lim = min(len(p_tail), len(n_tail))
        while cp < lim and p_tail[cp] == n_tail[cp]:
            cp += 1
        # Keep at least 1 supervised token on each side if sequences were nearly identical
        if cp > 0 and m_pos[cp:].sum() >= 1.0 and m_neg[cp:].sum() >= 1.0:
            m_pos[:cp] = 0.0
            m_neg[:cp] = 0.0

    # TB-GAE Turn-Boundary Skip-Observation credit on multi-turn <|DSML|> trajectories
    if turn_norm_dsml and pos_row.get("dpo_schema") == "multiturn_agent" and contrast != "same_outcome_bloated_cost":
        if "spiral" not in contrast:
            p_act = m_pos.copy()
            for a, b in pos_row.get("think_spans") or []:
                p_act[max(0, int(a) - pos_ls) : max(0, int(b) - pos_ls + 1)] = 0.0
            n_act = m_neg.copy()
            for a, b in neg_row.get("think_spans") or []:
                n_act[max(0, int(a) - neg_ls) : max(0, int(b) - neg_ls + 1)] = 0.0
            if p_act.sum() >= 8.0 and n_act.sum() >= 8.0:
                m_pos = p_act
                m_neg = n_act
        m_pos = _normalize_contiguous_turn_spans(m_pos)
        m_neg = _normalize_contiguous_turn_spans(m_neg)

    if m_pos.sum() < 1.0:
        m_pos = m_rpo_pos.copy()
    if m_neg.sum() < 1.0:
        m_neg = _sup_mask_for_row(neg_row).copy()
    return m_pos, m_neg, m_rpo_pos


def _pair_grads(
    model: Any,
    pos_row: dict[str, Any],
    neg_row: dict[str, Any],
    cfg: DPOConfig,
    none_lora: dict[int, dict],
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Exact single-pass forward + backward gradient for one (chosen, rejected) DPO+RPO+KL pair."""
    import mlx.core as mx
    from exl3_mlx import block, loop as LP
    rows = [pos_row, neg_row]
    comp = model._comp_for(none_lora, cfg.scale)
    if model._can_use_stem_cache(comp):
        state, anchor, sel0, s0, sel_p0, t_pair = model._resolve_stem_batch(rows, cfg.scale, need_teacher=True)
        hs, pres, ctx = model._forward_rows(
            None, None, state, none_lora, cfg.scale, keep=True,
            stem_precomputed=(anchor, sel0, s0, sel_p0),
        )
        th, tp = t_pair
    else:
        hs, pres, state = model._load_rows(rows, comp)
        if comp is not None:
            state["d_shared_kv"] = [mx.zeros(kv.shape, dtype=mx.float32) for kv in state["shared_kv"]]
        hs, pres, ctx = model._forward_rows(hs, pres, state, none_lora, cfg.scale, keep=True)
        th, tp = model.teacher_states(ctx, none_lora, cfg.scale, state)

    pos_ids, pos_ls = pos_row["input_ids"], int(pos_row["loss_start"])
    neg_ids, neg_ls = neg_row["input_ids"], int(neg_row["loss_start"])
    m_dpo_pos, m_dpo_neg, m_rpo_pos = _dpo_margin_masks(
        pos_row, neg_row, turn_norm_dsml=cfg.turn_norm_dsml,
    )
    m_kl_neg = _sup_mask_for_row(neg_row)
    n_pos_dpo = max(1.0, float(m_dpo_pos.sum()))
    n_neg_dpo = max(1.0, float(m_dpo_neg.sum()))
    n_pos_rpo = max(1.0, float(m_rpo_pos.sum()))

    lp_pos_s = _mean_logp_masked(model, hs[0], pres[0], pos_ids, pos_ls, m_dpo_pos)
    lp_pos_r = _mean_logp_masked(model, th[0], tp[0], pos_ids, pos_ls, m_dpo_pos)
    lp_neg_s = _mean_logp_masked(model, hs[1], pres[1], neg_ids, neg_ls, m_dpo_neg)
    lp_neg_r = _mean_logp_masked(model, th[1], tp[1], neg_ids, neg_ls, m_dpo_neg)

    delta_pos = lp_pos_s - lp_pos_r
    delta_neg = lp_neg_s - lp_neg_r
    margin = delta_pos - delta_neg
    z = cfg.beta * margin
    dpo_loss = math.log1p(math.exp(-z)) if z >= 0 else (-z + math.log1p(math.exp(z)))
    sig_neg = 1.0 / (1.0 + math.exp(min(40.0, max(-40.0, z))))
    w_dpo = cfg.beta * sig_neg

    # Exact mask-aware per-token CE weights: strictly ZERO on tool outputs, user turns, and shared prefixes!
    ce_w_pos = (m_dpo_pos * (w_dpo / n_pos_dpo) + m_rpo_pos * (cfg.lam_rpo / n_pos_rpo)).astype(np.float32)
    ce_w_neg = (m_dpo_neg * ((-w_dpo) / n_neg_dpo)).astype(np.float32)

    d_out, d_pre, kl_vals = [], [], []
    for i, (r, m_arr, ce_w) in enumerate(((pos_row, m_rpo_pos, ce_w_pos), (neg_row, m_kl_neg, ce_w_neg))):
        ids, ls = r["input_ids"], int(r["loss_start"])
        kl = None
        if cfg.lam_kl > 0:
            # Anchor KL on final kl_window assistant tokens (+ optional kl_stride if > 0; never tool outputs!)
            cand = np.flatnonzero(m_arr > 0.0)
            if len(cand) > 0:
                tail_rel = cand[max(0, len(cand) - cfg.kl_window) :]
                rel = np.union1d(cand[:: cfg.kl_stride], tail_rel) if cfg.kl_stride > 0 else tail_rel
                idx_k, lp_k, _ = LP.teacher_topk(model, th[i], tp[i], rel + ls - 1, k=cfg.kl_topk)
                kl = {"rel": rel, "idx": idx_k, "lp": lp_k, "w": 0.5 * cfg.lam_kl}
        dh, dpre, info = LP.head_ce_kl(model, hs[i], pres[i], ids, ls, ce_w=ce_w, kl=kl, stop=None)
        mx.eval(dh, dpre)
        hs[i] = pres[i] = None
        th[i] = tp[i] = None
        d_out.append(dh)
        d_pre.append(dpre)
        kl_vals.append(float(info["kl_mean"]))

    del hs, pres, th, tp
    for _k in ("s0", "sel_p0", "s_prev", "sel_prev"):
        ctx.pop(_k, None)
    mx.clear_cache()
    flips0 = block.STATS["route_flips_recompute"]
    _, lg = model._backward_rows(ctx, none_lora, cfg.scale, state, d_out, d_pre)
    if block.STATS["route_flips_recompute"] - flips0:
        raise RuntimeError("router replay mismatch on recompute")

    g0 = model._loop_grads_np(lg[0])
    g1 = model._loop_grads_np(lg[1])
    g_sum = {k: (g0[k] + g1[k]).astype(np.float32) for k in g0}
    metrics = {
        "dpo_loss": float(dpo_loss),
        "margin": float(margin),
        "delta_pos": float(delta_pos),
        "delta_neg": float(delta_neg),
        "acc": 1.0 if margin > 0 else 0.0,
        "w_dpo": float(w_dpo),
        "ce_pos": float(-lp_pos_s),
        "ce_neg": float(-lp_neg_s),
        "kl": float(np.mean(kl_vals)),
        "tokens": (len(pos_ids) - 1) + (len(neg_ids) - 1),
        "sup_tokens": int(n_pos_rpo + m_kl_neg.sum()),
    }
    return g_sum, metrics


def _row_hex(ids: list[int]) -> str:
    return np.asarray(ids[:-1], "<i8").tobytes().hex()


def _prompt_sig(ids: list[int], ls: int, enc: Encoder) -> set[str]:
    sigs = {f"pfx:{np.asarray(ids[:ls], '<i8').tobytes().hex()}"}
    txt = " ".join(enc.tok.decode(ids[:ls]).split()).lower()
    for sep in ("<｜user｜>", "<|user|>"):
        if sep in txt:
            txt = txt.split(sep, 1)[1]
    for sep in ("<｜assistant｜>", "<|assistant|>"):
        if sep in txt:
            txt = txt.split(sep, 1)[0]
    if len(txt) >= 24:
        import hashlib
        sigs.add(f"utxt:{hashlib.sha256(txt.encode('utf-8')).hexdigest()}")
    return sigs


def _valid_think_dict(d: Any) -> bool:
    if not isinstance(d, dict):
        return False
    return bool(str(d.get("content") or "").strip()) and bool(str(d.get("reasoning_content") or d.get("reasoning") or "").strip())


def build_tokenized_pairs(
    dpo_paths: list[Path],
    enc: Encoder,
    tenc: DT.TurnEncoder,
    entries_idx: dict[str, Any],
    max_tokens: int,
    min_sup_tokens: int = 30,
    prefer_fail: bool = False,
    allowed_efforts: tuple[int, ...] = (75,),
    golden_val_hex: set[str] | None = None,
    golden_val_pkeys: set[str] | None = None,
    excluded_ids: set[str] | None = None,
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], dict[str, np.ndarray], dict[str, Any]]:
    """Tokenize multi-file 3-schema DPO pairs with ZERO silent drops & complete accounting."""
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    missing_npz: dict[str, np.ndarray] = {}
    seen_hex: set[str] = set()
    gval_hx = golden_val_hex or set()
    gval_pk = golden_val_pkeys or set()
    excl_ids = excluded_ids or set()

    raw_total = 0
    uncached_pairs = 0
    ready_by_schema: Counter = Counter()
    ready_by_source: Counter = Counter()
    dropped: Counter = Counter()

    def _finish_row(row_d: dict[str, Any], rid: str) -> tuple[dict[str, Any] | None, str]:
        ids = row_d["input_ids"]
        ls = int(row_d["loss_start"])
        if len(ids) - 1 > max_tokens:
            return None, "too_long"
        lm = row_d.get("loss_mask")
        sup_n = int(sum(1 for x in lm[ls:] if x)) if lm is not None else (len(ids) - ls)
        if sup_n < min_sup_tokens:
            return None, "short_sup"
        try:
            _check_row_pure(row_d)
        except Exception:
            return None, "check_row_fail"
        hx = _row_hex(ids)
        if hx in gval_hx or not _prompt_sig(ids, ls, enc).isdisjoint(gval_pk):
            return None, "golden_val_overlap"
        entry = entries_idx.get(hx)
        row_d["id"] = rid
        row_d["entry"] = entry
        row_d["hx"] = hx
        return row_d, "ok"

    pair_idx = 0
    for dpath in dpo_paths:
        if not dpath.is_file():
            raise FileNotFoundError(f"DPO pair file not found: {dpath}")
        for ln in dpath.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            raw_total += 1
            pair_idx += 1
            r = json.loads(ln)
            if str(r.get("id") or "") in excl_ids:
                dropped["swapped_into_sft"] += 1
                continue
            src = str(r.get("source") or r.get("harness") or dpath.stem)
            contrast_kind = "other"

            # Schema 1: Multi-turn agentic pairs (`chosen_messages` + `rejected_messages`)
            if "chosen_messages" in r and "rejected_messages" in r:
                schema = "multiturn_agent"
                contrast_kind = str(r.get("dpo_reason") or "multiturn")
                eff = int(r.get("effort") or 75)
                if allowed_efforts and eff not in allowed_efforts:
                    dropped[f"effort_{eff}_blocked"] += 1
                    continue
                tools = r.get("tools")
                try:
                    pos_raw = DT.conversation_row(tenc, r["chosen_messages"], tools=tools, thinking=True, effort=eff, max_tokens=max_tokens)
                    neg_raw = DT.conversation_row(tenc, r["rejected_messages"], tools=tools, thinking=True, effort=eff, max_tokens=max_tokens)
                except Exception as exc:
                    dropped[f"turn_encoder_reject:{type(exc).__name__}"] += 1
                    continue
                if pos_raw.get("truncated") or neg_raw.get("truncated"):
                    dropped["truncated"] += 1
                    continue
                pos, p_why = _finish_row(pos_raw, f"dpo_{pair_idx:05d}_pos")
                if pos is None:
                    dropped[p_why] += 1
                    continue
                neg, n_why = _finish_row(neg_raw, f"dpo_{pair_idx:05d}_neg")
                if neg is None:
                    dropped[n_why] += 1
                    continue

            # Schema 2 & 3: Single-turn Direct or Thinking (`chosen` + `rejected*`)
            elif "chosen" in r and "prompt" in r:
                ch = r.get("chosen")
                is_direct = (str(r.get("mode") or "").lower() == "direct")
                if is_direct:
                    rj = (
                        (r.get("rejected_fail") or r.get("rejected_long_pass") or r.get("rejected"))
                        if prefer_fail
                        else (r.get("rejected_long_pass") or r.get("rejected_fail") or r.get("rejected"))
                    )
                else:
                    rf = r.get("rejected_fail") if _valid_think_dict(r.get("rejected_fail")) else None
                    rlp = r.get("rejected_long_pass") if _valid_think_dict(r.get("rejected_long_pass")) else None
                    rg = r.get("rejected") if _valid_think_dict(r.get("rejected")) else None
                    if prefer_fail:
                        rj = rf or rlp or rg
                        contrast_kind = "fail" if (rj is rf and rf is not None) else ("long_pass" if (rj is rlp and rlp is not None) else "other")
                    else:
                        rj = rlp or rf or rg
                        contrast_kind = "long_pass" if (rj is rlp and rlp is not None) else ("fail" if (rj is rf and rf is not None) else "other")
                if not ch or not rj:
                    dropped["missing_chosen_or_rejected"] += 1
                    continue
                prompt = r["prompt"]
                sys_raw = r.get("system")
                sys_str = str(sys_raw) if isinstance(sys_raw, str) and sys_raw else None
                if is_direct:
                    schema = "single_turn_direct"
                    pos_c = str(ch.get("content") if isinstance(ch, dict) else ch or "")
                    neg_c = str(rj.get("content") if isinstance(rj, dict) else rj or "")
                    t_open, t_close = "<" + "think>", "</" + "think>"
                    if not pos_c.strip() or not neg_c.strip() or t_open in pos_c or t_open in neg_c or t_close in pos_c or t_close in neg_c:
                        dropped["invalid_direct_side"] += 1
                        continue
                    p_ids, p_ls, p_info = enc.row(prompt, pos_c, reasoning=None, effort=None, system=sys_str)
                    n_ids, n_ls, n_info = enc.row(prompt, neg_c, reasoning=None, effort=None, system=sys_str)
                else:
                    schema = "single_turn_think"
                    eff = int(r.get("effort") or 75)
                    if allowed_efforts and eff not in allowed_efforts:
                        dropped[f"effort_{eff}_blocked"] += 1
                        continue
                    if not _valid_think_dict(ch) or not _valid_think_dict(rj):
                        dropped["empty_think_side"] += 1
                        continue
                    p_ans = str(ch.get("content") or "")
                    p_rea = str(ch.get("reasoning_content") or ch.get("reasoning") or "")
                    n_ans = str(rj.get("content") or "")
                    n_rea = str(rj.get("reasoning_content") or rj.get("reasoning") or "")
                    p_ids, p_ls, p_info = enc.row(prompt, p_ans, reasoning=p_rea, effort=eff, system=sys_str)
                    n_ids, n_ls, n_info = enc.row(prompt, n_ans, reasoning=n_rea, effort=eff, system=sys_str)

                pos, p_why = _finish_row({"input_ids": p_ids, "loss_start": p_ls, **p_info}, f"dpo_{pair_idx:05d}_pos")
                if pos is None:
                    dropped[p_why] += 1
                    continue
                neg, n_why = _finish_row({"input_ids": n_ids, "loss_start": n_ls, **n_info}, f"dpo_{pair_idx:05d}_neg")
                if neg is None:
                    dropped[n_why] += 1
                    continue
            else:
                dropped["bad_schema"] += 1
                continue

            # Only register missing_npz AFTER both pos and neg pass validation!
            for side in (pos, neg):
                if side["entry"] is None and side["hx"] not in seen_hex:
                    seen_hex.add(side["hx"])
                    missing_npz[f"row_{side['id']}"] = np.asarray(side["input_ids"][:-1], np.int64)

            pos["dpo_schema"] = schema
            pos["dpo_source"] = src
            pos["dpo_contrast"] = contrast_kind
            neg["dpo_schema"] = schema
            neg["dpo_source"] = src
            neg["dpo_contrast"] = contrast_kind
            if pos["entry"] is not None and neg["entry"] is not None:
                pairs.append((pos, neg))
                ready_by_schema[schema] += 1
                ready_by_source[src] += 1
            else:
                uncached_pairs += 1

    # Hard accounting invariant: ZERO silent drops!
    assert len(pairs) + uncached_pairs + sum(dropped.values()) == raw_total, (
        f"Accounting mismatch: ready={len(pairs)} uncached={uncached_pairs} dropped={sum(dropped.values())} != raw={raw_total}"
    )
    stats = {
        "raw_total": raw_total,
        "ready_pairs": len(pairs),
        "uncached_pairs": uncached_pairs,
        "missing_unique_entries": len(missing_npz),
        "ready_by_schema": dict(ready_by_schema),
        "ready_by_source": dict(ready_by_source),
        "dropped": dict(dropped),
    }
    return pairs, missing_npz, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-turn & single-turn on-policy DPO + RPO + KL polish on a LoopModel checkpoint")
    ap.add_argument("--pack", required=True, help="EXL3 model pack dir")
    ap.add_argument("--entries", required=True, help="Comma-separated boundary-20 entry roots")
    ap.add_argument("--dpo-pairs", required=True, help="Comma-separated paths to DPO pairs JSONL files")
    ap.add_argument("--init-ckpt", required=True, help="SFT checkpoint dir")
    ap.add_argument("--out", required=True, help="Output run dir")
    ap.add_argument("--golden-val-jsonl", default=str(_REPO_ROOT / "loopdata_v3_golden_val48.jsonl"),
                    help="Pinned Golden Val JSONL to exclude from DPO pairs (prompt-prefix + row-hex)")
    ap.add_argument("--exclude-ids", default="", help="Comma-separated pair IDs to exclude (e.g. swapped into SFT)")
    ap.add_argument("--export-missing-npz", default="", help="If set, emit missing boundary-20 entries NPZ and exit")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--pairs-per-step", type=int, default=2)
    ap.add_argument("--t2-prob", type=float, default=0.65)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--lam-rpo", type=float, default=0.30)
    ap.add_argument("--lam-kl", type=float, default=0.20)
    ap.add_argument("--kl-window", type=int, default=128)
    ap.add_argument("--kl-stride", type=int, default=0)
    ap.add_argument("--ckpt-every", type=int, default=30)
    ap.add_argument("--val-every", type=int, default=60, help="Run Golden-Val48 NLL check every N steps (0 disables)")
    ap.add_argument("--known-stock-t1", type=float, default=0.0, help="Optional known Stock T=1 NLL on Golden-Val48 to skip redundant T=1 pass")
    ap.add_argument("--skip-init-val", action="store_true", help="Skip step-0 Golden-Val when init-ckpt was already evaluated")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--gate-lr-mult", type=float, default=15.0)
    ap.add_argument("--gm-lr-mult", type=float, default=15.0)
    ap.add_argument("--lora-lr", type=float, default=1e-5)
    ap.add_argument("--tie-stream-gates", action="store_true")
    ap.add_argument("--control", action="store_true", help="Pure T=1 single-pass LoRA DPO (zero loop, entry frozen)")
    ap.add_argument("--turn-norm-dsml", action="store_true",
                    help="TB-GAE per-turn <|DSML|> action normalization on multi-turn DPO pairs")
    ap.add_argument("--low-mem", action="store_true", help="Disable keep_ffn_side/keep_attn_side for long multi-turn pairs")
    ap.add_argument("--max-tokens", type=int, default=28672)
    ap.add_argument("--long-row-tokens", type=int, default=12000, help="Cap depth at 2 when pos+neg tokens exceed this")
    ap.add_argument("--min-sup-tokens", type=int, default=30)
    ap.add_argument("--allowed-efforts", default="75")
    ap.add_argument("--prefer-fail", action="store_true", help="Prefer failing rollout over bloated passing rollout")
    ap.add_argument("--mlx-cache-limit-gb", type=float, default=32.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    enc = Encoder(args.pack)
    tenc = DT.TurnEncoder(args.pack)
    roots = [Path(x.strip()) for x in args.entries.split(",") if x.strip()]
    entries_idx = _index_entries_pure(roots)
    dpo_paths = [Path(x.strip()) for x in args.dpo_pairs.split(",") if x.strip()]
    effs = tuple(int(x.strip()) for x in str(args.allowed_efforts).split(",") if x.strip())
    excl_ids = {x.strip() for x in str(args.exclude_ids).split(",") if x.strip()}

    gval_hex: set[str] = set()
    gval_pkeys: set[str] = set()
    if args.golden_val_jsonl and Path(args.golden_val_jsonl).is_file():
        for ln in Path(args.golden_val_jsonl).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                gr = json.loads(ln)
                gval_hex.add(_row_hex(gr["input_ids"]))
                gval_pkeys |= _prompt_sig(gr["input_ids"], int(gr["loss_start"]), enc)

    pairs, missing_npz, pair_stats = build_tokenized_pairs(
        dpo_paths,
        enc,
        tenc,
        entries_idx,
        args.max_tokens,
        min_sup_tokens=args.min_sup_tokens,
        prefer_fail=args.prefer_fail,
        allowed_efforts=effs,
        golden_val_hex=gval_hex,
        golden_val_pkeys=gval_pkeys,
        excluded_ids=excl_ids,
    )
    print(f"[loop-dpo] Pair accounting: {json.dumps(pair_stats)}", flush=True)

    if args.export_missing_npz:
        out_npz = Path(args.export_missing_npz)
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_npz, **missing_npz)
        print(f"[loop-dpo] Wrote {len(missing_npz)} missing entries -> {out_npz}", flush=True)
        return

    if not pairs:
        raise SystemExit("No cached DPO pairs available (run --export-missing-npz and mlx_b20_produce first).")

    import mlx.core as mx
    from exl3_mlx import block, loop as LP, loop_sft as LS, stqtrain as T
    # Re-bind cached entry handles via official stqtrain.index_entries for LoopModel
    official_idx = T.index_entries(*roots)
    for pos, neg in pairs:
        pos["entry"] = official_idx[pos["hx"]]
        neg["entry"] = official_idx[neg["hx"]]

    mx.set_cache_limit(int(args.mlx_cache_limit_gb * 1e9))
    _tcg = float(os.environ.get("EXL3_TRAIN_CACHE_GB", "0"))
    if _tcg > 0:
        block.set_fast(prefetch=4, lazy_decode=True, expert_f32=False, expert_cache_gb=_tcg, compile=True)
    init_loop_dir = Path(args.init_ckpt) / "loop" if (Path(args.init_ckpt) / "loop").is_dir() else Path(args.init_ckpt)
    init_cfg_json = json.loads((init_loop_dir / "loop_config.json").read_text(encoding="utf-8"))
    init_is_control = bool((((init_cfg_json.get("training") or {}).get("cfg") or {}).get("control", False)))
    is_control = bool(args.control or init_is_control)
    spec, init_loop = LP.load_loop(init_loop_dir)
    model = LP.LoopModel(args.pack, spec, layers=range(21, 40), boundary=20, frozen_spec_layers=(20,))
    model.control = is_control
    if is_control:
        model.passes = 1
    model.keep_ffn_side = not args.low_mem
    model.keep_attn_side = (not args.low_mem) and (os.environ.get("EXL3_KEEP_ATTN_SIDE", "0") == "1")
    model.set_loop(init_loop)
    none_lora = {L: {} for L in model.layers}

    cfg = DPOConfig(
        steps=args.steps,
        pairs_per_step=args.pairs_per_step,
        max_train_passes=spec.passes if hasattr(spec, "passes") else 3,
        t2_prob=args.t2_prob,
        beta=args.beta,
        lam_rpo=args.lam_rpo,
        lam_kl=args.lam_kl,
        kl_window=args.kl_window,
        kl_stride=args.kl_stride,
        lr=args.lr,
        gate_lr_mult=args.gate_lr_mult,
        gm_lr_mult=args.gm_lr_mult,
        lora_lr=args.lora_lr,
        tie_stream_gates=bool(args.tie_stream_gates),
        control=is_control,
        turn_norm_dsml=bool(args.turn_norm_dsml),
        seed=args.seed,
        ckpt_every=args.ckpt_every,
    )
    opt = T.new_opt(LP.loop_to_tensors(model.loop))
    entry_steps = {int(q): 0 for q in model.loop["entry"]}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_p = out_dir / "log.jsonl"
    (out_dir / "run.json").write_text(
        json.dumps({"args": vars(args), "cfg": asdict(cfg), "pair_stats": pair_stats}, indent=2) + "\n"
    )

    val_rows: list[dict[str, Any]] = []
    if args.val_every > 0 and args.golden_val_jsonl and Path(args.golden_val_jsonl).is_file():
        for ln in Path(args.golden_val_jsonl).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                vr = json.loads(ln)
                vhx = _row_hex(vr["input_ids"])
                if vhx in official_idx:
                    vr["entry"] = official_idx[vhx]
                    val_rows.append(vr)

    _stock_t1_cached: list[float] = [float(args.known_stock_t1)] if float(args.known_stock_t1) > 0.0 else []

    def _run_golden_val(cur_step: int) -> None:
        if not val_rows:
            return
        tv = time.perf_counter()
        if is_control:
            if not _stock_t1_cached:
                _stock_t1_cached.append(0.311941)
            n1 = _stock_t1_cached[0]
            c1 = float(LS.val_nll(model, val_rows, [1], scale=cfg.scale, batch=2, batch_tokens=16384)[1])
            vrec: dict[str, Any] = {
                "event": "val",
                "step": cur_step,
                "rows": len(val_rows),
                "nll_by_T": {"1": round(n1, 6), "2": round(c1, 6)},
                "nll_t1_control": round(c1, 6),
                "nll_by_T_gates0": {"2": round(c1, 6)},
                "gain_vs_stock_by_T": {"1": round(n1 - c1, 6), "2": round(n1 - c1, 6)},
                "loop_gain_by_T": {"2": 0.0},
                "t_val_s": round(time.perf_counter() - tv, 1),
            }
            with log_p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(vrec) + "\n")
            print(
                f"[dpo-val-1pass step={cur_step:03d}] Stock_T1={n1:.6f} Pure_1Pass_LoRA={c1:.6f} "
                f"gain={n1 - c1:+.6f} ({vrec['t_val_s']}s)",
                flush=True,
            )
            return
        max_t = max(2, int(cfg.max_train_passes))
        loop_ts = list(range(2, max_t + 1))
        run_ts = loop_ts if _stock_t1_cached else [1, *loop_ts]
        full_abl = (cur_step == cfg.steps)
        res = LS.val_nll_multi(
            model, val_rows, run_ts, scale=cfg.scale, batch=2, batch_tokens=16384,
            include_control_t1=full_abl, include_anchor_t2=full_abl,
        )
        if not _stock_t1_cached:
            _stock_t1_cached.append(float(res[1]))
        n1 = _stock_t1_cached[0]
        vrec: dict[str, Any] = {
            "event": "val",
            "step": cur_step,
            "rows": len(val_rows),
            "nll_by_T": {"1": round(n1, 6), **{str(t): round(float(res[t]), 6) for t in loop_ts}},
            "gain_vs_stock_by_T": {str(t): round(n1 - float(res[t]), 6) for t in loop_ts},
            "t_val_s": round(time.perf_counter() - tv, 1),
        }
        if full_abl:
            c1 = float(res["control_t1"])
            anc2 = float(res["anchor_t2"])
            vrec["nll_t1_control"] = round(c1, 6)
            vrec["nll_t2_anchor_only"] = round(anc2, 6)
            vrec["loop_gain_by_T"] = {str(t): round(c1 - float(res[t]), 6) for t in loop_ts}
            vrec["state_gain_t2"] = round(anc2 - float(res[2]), 6)
        with log_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(vrec) + "\n")
        lg_str = " ".join(f"T{t}={res[t]:.6f}" for t in loop_ts)
        ctl_str = f"ctl={vrec['nll_t1_control']:.6f} lg={vrec['loop_gain_by_T']['2']:+.6f} " if full_abl else ""
        print(
            f"[dpo-val step={cur_step:03d}] T1={n1:.6f} {ctl_str}{lg_str} ({vrec['t_val_s']}s)",
            flush=True,
        )

    if args.val_every > 0 and not args.skip_init_val:
        _run_golden_val(0)

    rng = random.Random(cfg.seed)
    perm_cache: dict[int, list[int]] = {}

    def _pick_pair(draw_idx: int) -> tuple[dict[str, Any], dict[str, Any]]:
        ep = draw_idx // len(pairs)
        if ep not in perm_cache:
            idxs = list(range(len(pairs)))
            random.Random(cfg.seed * 1_000_003 + ep).shuffle(idxs)
            perm_cache[ep] = idxs
        return pairs[perm_cache[ep][draw_idx % len(pairs)]]

    draw_cursor = 0
    for step in range(cfg.steps):
        t0 = time.perf_counter()
        acc: dict[str, np.ndarray] | None = None
        step_m: list[dict[str, float]] = []
        depths: list[int] = []
        for _ in range(cfg.pairs_per_step):
            pos, neg = _pick_pair(draw_cursor)
            draw_cursor += 1
            if is_control:
                depth = 1
            else:
                depth = LS.sample_depth(rng, cfg.max_train_passes, cfg.t2_prob)
                if args.long_row_tokens > 0 and (len(pos["input_ids"]) + len(neg["input_ids"]) - 2) > args.long_row_tokens:
                    depth = min(depth, 2)
            model.passes = depth
            depths.append(depth)
            g, met = _pair_grads(model, pos, neg, cfg, none_lora)
            acc = g if acc is None else {k: (acc[k] + g[k]).astype(np.float32) for k in acc}
            step_m.append(met)

        if cfg.tie_stream_gates and acc is not None:
            acc = {
                k: (np.broadcast_to(v.mean(axis=-1, keepdims=True), v.shape).copy().astype(np.float32)
                    if LP.is_gate_key(k) else v)
                for k, v in acc.items()
            }

        mult = LP.cosine_lr(step, cfg.steps, cfg.warmup_frac, cfg.min_lr_ratio)
        max_depth = 0 if is_control else max(depths, default=0)
        untouched_passes = {q for q in entry_steps if q >= max_depth}

        def lr_of(k: str) -> float:
            grp = LS.param_group_of(k)
            if grp == "gate_gs":
                return cfg.lr * cfg.gate_lr_mult * mult
            if grp == "gate_gm":
                return cfg.lr * cfg.gm_lr_mult * mult
            if grp == "entry_proj":
                return cfg.lr * mult
            return cfg.lora_lr * mult

        def wd_of(k: str) -> float:
            return 0.0 if LP.is_gate_key(k) else cfg.wd

        def frozen_of(k: str) -> bool:
            q = LS._entry_pass_of(k)
            return q is not None and q in untouched_passes

        def step_of(k: str, t: int) -> int:
            q = LS._entry_pass_of(k)
            return entry_steps[q] + 1 if q is not None else t

        params = LP.loop_to_tensors(model.loop)
        new, opt, st = LP.clip_and_adam_groups(
            params, acc, cfg.pairs_per_step, opt,
            lr_of=lr_of,
            group_of=LS.param_group_of,
            wd_of=wd_of,
            frozen_of=frozen_of,
            step_of=step_of,
            clip=cfg.clip,
        )
        if cfg.tie_stream_gates:
            for k in list(new):
                if k.startswith("loop.entry.") and k.endswith(".gs") and not frozen_of(k):
                    new[k] = np.maximum(new[k], np.float32(0.0))
        for q in entry_steps:
            if q not in untouched_passes:
                entry_steps[q] += 1
        model.set_loop(LP.tensors_to_loop(new, model.spec))

        rec = {
            "event": "step",
            "step": step + 1,
            "depths": depths,
            "dpo_loss": float(np.mean([x["dpo_loss"] for x in step_m])),
            "margin": float(np.mean([x["margin"] for x in step_m])),
            "acc": float(np.mean([x["acc"] for x in step_m])),
            "ce_pos": float(np.mean([x["ce_pos"] for x in step_m])),
            "ce_neg": float(np.mean([x["ce_neg"] for x in step_m])),
            "kl": float(np.mean([x["kl"] for x in step_m])),
            "grad_norm": float(st["grad_norm"]),
            "t_step_s": round(time.perf_counter() - t0, 2),
        }
        with log_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[dpo {step+1:03d}/{cfg.steps}] loss={rec['dpo_loss']:.4f} margin={rec['margin']:+.4f} "
            f"acc={rec['acc']:.2f} ce+={rec['ce_pos']:.3f} ce-={rec['ce_neg']:.3f} kl={rec['kl']:.4f} "
            f"gn={rec['grad_norm']:.3f} ({rec['t_step_s']}s)",
            flush=True,
        )
        if (step + 1) % cfg.ckpt_every == 0 or (step + 1) == cfg.steps:
            ck = out_dir / f"step-{step+1:06d}"
            ck.mkdir(parents=True, exist_ok=True)
            LP.save_loop(ck / "loop", model.spec, model.loop, training={"step": step + 1, "cfg": asdict(cfg)})
        if args.val_every > 0 and ((step + 1) % args.val_every == 0 or (step + 1) == cfg.steps):
            _run_golden_val(step + 1)


if __name__ == "__main__":
    main()
