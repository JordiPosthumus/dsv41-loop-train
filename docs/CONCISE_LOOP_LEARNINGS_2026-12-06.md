# Concise Loop & Untied `T=2` Learnings (`2026-12-06`)

**Scope:** Root-cause analysis and clean-room training recipe for simultaneously **increasing frontier reasoning & multi-turn agentic accuracy** while **decreasing `<think>` token verbosity** on `DeepSeek-V4.1-Flash-1017` (`sushi-dsv41-loop-v1`, 5-target `wq_a, wkv, wq_b, wo_b, w2`, core `L24–35`, coda `L36–37`, `L38–39` frozen; runtime paired with `christopherowen/spark-ds41f` PR #1357 on `candidate-78` or `beamivalice/sushi`).

> **Benchmark Policy:** External documentation reports **model-level accuracy (`Pass@1`), M3 Ultra held-out `Golden-Val48` NLL, and output/reasoning token-length distributions** only (no Spark wall-clock or `tok/s` claims against unreleased `candidate-NN` branches).

---

## 1. Forensic Diagnosis of `<think>` Verbosity (`lcb53 @ 64k`)

Decomposing all 53 responses of `v3-agentic-clean-step000200` (`T=2, ω=0.0`) with the official `DeepSeek-V4.1` tokenizer:
- **`96.43%` of all emitted tokens** were hidden `<think>` tokens (`831,570 / 862,323`).
- On problems exceeding `15k` tokens (`82.9%` of total tokens), **`44.1%` (`~8,790t` per problem) was post-derivation repetition** *after* the working algorithm was already derived:
  - `10.1%` writing `5.2` full Python draft rehearsals inside `<think>`, and
  - `34.0%` running `33.6` `"Wait / let's double-check..."` sample re-simulation loops.

---

## 2. Four Verbosity Root Causes Fixed in `v3` / `v4`

1. **Wilks $L_{(1)}$ Purity + Stratified Wait-Density Filtering (`scripts/build_concise_sft_and_dpo_v4.py`):**
   - Removed anti-Wilks `>=12k` long-chain traces and `dpo_swap_map` swaps, fixed `CODE_DRAFT_RE` fence-pair counting, and stratified `LC Hard` filtering by low `Wait / 1k tok` density (`loopdata_v3_untied_pareto_v4`: `790` clean rows, `0` 13-gram benchmark overlaps).
2. **Uniform Supervised CE (`--surprisal-alpha 0.0`):**
   - Removed Stock surprisal weighting (`0.75`), which previously down-weighted predictable `</think>` sign-offs (`~0.81x`) while boosting mid-chain `"Wait..."` pivots (`~2.1x`).
3. **Tail-Only KL Anchor (`--kl-stride 0 --kl-window 128`) + 100% `Direct`-Only `ret` (`96` rows):**
   - Reduced `<think>` Stock KL anchor positions **`28×` (`92.9 → 3.3` tok/row)** and removed all `<think>` rows from `ret` so Pass 2 experiences zero KL resistance against concise `</think>` termination.
4. **Architectural Compute Breakeven (`T=2` = `52` vs `40` Layer-Blocks):**
   - Repeating the 12 core layers (`L24–35`) once adds `+30%` active layer evaluations per token (`52 / 40 = 1.30x`), so any **`>= 23.1%` token reduction** evaluates strictly fewer total transformer layer-blocks per task than 1-pass Stock `T=1`.

---

## 3. Three Untied `T=2` Breakthroughs (`v3-untied-t2-dpo-final`)

1. **Dedicated `T=2` Stem Specialization (`--max-train-passes 2`):**
   - In `stem` mode, Pass 0 (`L24–35`) runs Stock weights (`{}`) while Pass 1 runs `entry.p1 + core_lora`. Training with `max_train_passes=3` forced `core_lora` to compromise between Pass 1 and Pass 2 input distributions even when deployed at `T=2`. Setting `--max-train-passes 2` makes Pass 0 (`Stock`) and Pass 1 (`entry.p1 + core_lora`) 100% dedicated `T=2` specialists with zero runtime changes.
2. **Signed Per-Channel `entry.p1.gs` Preservation (`--warmstart-entry-min-gs 0.0`):**
   - Warm-starting with `min_gs=0.015` previously clamped all `10,199` (`49.8%`) negative contrast channels of `entry.p1.gs` to `+0.015` at Step 0. Preserving signed `gs` (`min_gs=0.0`) jumped 48-row `Golden-Val` **`loop_gain_T2` `6.54×` (`+0.39e-3 → +2.56e-3` nats)** in 32 pilot steps.
3. **`<think>`-Span-Only Multi-Turn DPO Masking (`scripts/loop_dpo_train.py`):**
   - Intersecting `m_pos, m_neg` with `think_spans` on `same_outcome_bloated_cost` multi-turn pairs prevents negative DPO gradients from penalizing valid `<|DSML|>` tool calls, lifting `Agentic19` from `15/19 (78.9%)` to **`18/19 (94.7% final, 19/19 = 100% public)`** at **`-31.4%` median tokens**.

---

## 4. Inference Effort & `LoopCD` Token-Efficiency Laws (13-Cell Controlled Sweep)

1. **`high` (`75`) strictly Pareto-dominates `max` (`100`):** Raising thinking effort from `high` to `max` reduced `LCB Hard-20` accuracy by `-5.0 pp` (`90% → 85%`) while inflating median tokens `+17.7%` (`11,201t → 13,188t`).
2. **Zero-CoT (`off`) recurrent depth is a major capability + brevity win:** `T=2, ω=0.0 | off` gained **`+10.0 pp`** on `LCB Hard-20` (`45% → 55%`) while cutting median tokens **`-32.7%`** (`2,276t → 1,531t`).
3. **`LoopCD ω > 0` boosts `low` (`50`) IQ and tames right-tail bloat:** `T=2, ω=0.15 | low` and `T=3, ω=0.30 | low` rose `+5.0 pp` over Stock `low` (`80% → 85%`), while `T=3, ω=0.30 | high` achieved `0` `64k` cap hits and `-15.0%` median tokens vs Stock `high`.
