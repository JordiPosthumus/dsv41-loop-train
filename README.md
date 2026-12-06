# DeepSeek-V4.1-Flash Recurrent Loop Training (`dsv41-loop-train`)

Clean-room data generation, Wilks order-statistic filtering, multi-pass recurrent Loop SFT, Stage-2 monotonic conciseness DPO, and deterministic evaluation suite for **`DeepSeek-V4.1-Flash-1017`** (`sushi-dsv41-loop-v1`, zero-fork compatible with `spark-ds41f` PR #1357).

> **Before modifying any generator, dataset builder, or training script:** read [AGENTS.md](./AGENTS.md), [STANDING_RULES.md](./STANDING_RULES.md), and [docs/CONCISE_LOOP_LEARNINGS_2026-12-06.md](./docs/CONCISE_LOOP_LEARNINGS_2026-12-06.md).

---

## 1. Architecture Contract (`sushi-dsv41-loop-v1`)

| Parameter | Production Value | Notes |
|---|---|---|
| Base Model | `DeepSeek-V4.1-Flash-1017` (`40` layers, `4`-stream mHC, MLA + MoE) | Zero base-weight modifications |
| Prelude (`L0–23`) | Frozen (`1` pass) | Cached at boundary `L20` (`entries_v1..v3d`) for fast training |
| Recurrent Core (`L24–35`) | Adapted (`T = 2` or `T = 3` passes) | Shared rank-16 LoRA (`--scale 2.0`) + per-pass `entry` gates (`p1`, `p2`) |
| Coda (`L36–37`) | Adapted (`--coda-lora-layers 2`) | Rank-16 LoRA (`--scale 2.0`) |
| Readout (`L38–39`) | **Strictly Frozen** | Preserves `0.9802` post-RMSNorm cosine alignment with DSpark `mtp.0.main_proj` |
| LoRA Targets (`5`) | `wq_a, wkv, wq_b, wo_b, w2` | Matches fused BF16 Tensor-Core hooks (`delta_rms_match = false`) |

---

## 2. Repository Map for Collaborating Agents

### Docs & Standing Rules
- [AGENTS.md](./AGENTS.md) & [STANDING_RULES.md](./STANDING_RULES.md) — Mandatory invariants (`effort = 75` for all `<think>` traces, `enable_thinking = False` for Direct, `drop_thinking = False` multi-turn fidelity, `0` 13-gram benchmark overlap, `0` private data).
- [docs/CONCISE_LOOP_LEARNINGS_2026-12-06.md](./docs/CONCISE_LOOP_LEARNINGS_2026-12-06.md) — Forensic breakdown of `<think>` verbosity (`44.1%` post-derivation `"Wait..."` & code-rehearsal waste), loss/KL fixes, TP=3 wall-clock breakeven laws, and 13-cell Ring 2 inference grid search.
- [docs/v3_order_statistics_methodology.md](./docs/v3_order_statistics_methodology.md) — Wilks $L_{(1)} = \min_{i \in \text{pass}} L_i$ shortest-verified-pass order-statistic theory.

### Dataset Builders & Decontamination
- `scripts/build_loopdata_v3.py` — Phase-2A full-spectrum multi-turn + Wilks-20 dataset builder (`loopdata_v3_agentic_v1`).
- `scripts/build_concise_sft_and_dpo_v3.py` — **Current canonical builder** producing:
  1. **De-bloated SFT (`loopdata_v3_concise_agentic_v3/`):** `788` clean rows (`644` `train_sup` + `96` `Direct`-only `ret` + `48` `Golden-Val48`), `-44.5%` token bloat reduction vs Phase-2A (`757,455` supervised tokens), `26.24%` multi-turn agentic row share (`36.07%` token share), `0` 13-gram benchmark overlaps.
  2. **Curated Monotonic Stage-2 DPO (`v3_traces/v3_dpo_curated_concise.jsonl`):** `253` prompt-matched pairs across Single-Turn Math/LC/CF/Systems (`171`), Multi-Turn `<|DSML|>` `DSH+Hermes` (`39`), and Hard Direct Multi-Hop (`43`). Enforces `len(y-) >= 1.15 * len(y+)` on failed rollouts and `>= 1.75x` on long-pass rollouts.
- `v3_generators/` — Clean-room on-policy generators (Wilks-20 LeetCode/Math/Systems, Codeforces Div1, Multi-Turn `gen_dsh_hermes_agents.py`, `GroundedFaith` counterfactual/ledger generators, and 13-gram `loop_decontam.py`).

### Trainers (`mlx-stq-trainer` + Stage-2 DPO)
- `../mlx-stq-trainer/tools/loop_sft_train.py` & `../mlx-stq-trainer/src/exl3_mlx/loop_sft.py` — Apple Silicon MLX recurrent Loop SFT trainer supporting boundary-20 entry caching (`EXL3_STEM_CACHE_GB=64`), `--anchor-dropout`, `--partial-anchor-dropout`, `--cot-elision-prob`, `--prog-margin-w`, `--kl-window`, and `--kl-stride`.
- `scripts/loop_dpo_train.py` — Multi-pass recurrent Loop DPO + RPO + tail-only Stock KL trainer (`<think>`-masked on length-bloat pairs so verified final code is never penalized).
- `scripts/refit_mtp_main_proj.py` — Optional closed-form FP64 Ridge alignment diagnostic for DSpark `mtp.0.main_proj` (`KL = 0.000`).

### Deterministic Live Evaluation Harnesses (`0` LLM Judges)
- `scripts/eval_grounded_faith40.py` & `scripts/eval_grounded_faith_hard24.py` — 64 deterministic clinical, financial, legal, and Unix manpage hallucination traps (`Direct` + `Think`, verbatim `>=20`-char substring + numeric verifiers).
- `v3_generators/gen_dsh_hermes_agents.py --eval` — 16 held-out multi-turn `DSH` + `Hermes` coding/ops episodes (`effort = 75`, `temp = 0.0`).
- `scripts/eval_agentic19_native_dsml.py` — 19-repo bugfix suite using native DeepSeek-V4.1 `<|DSML|>` tool calling (`drop_thinking = False`, `effort = high`, `max_turns = 12`).
- `../dsv41-loop-eval/bench_data/lcb_eval.py` & `scripts/regrade_lcb53_batched.py` — `LiveCodeBench v6` (`hard20_disjoint.txt` & `lcb53.txt` @ `64k`, `effort = high`, `temp = 1.0`).
- `scripts/run_overnight_grid_search.py` & `scripts/run_final_adapter_evals.py` — Automated solo TP=3 Ring benchmark runners.
- `scripts/live_dashboard.py` (`:8765`) & `scripts/v3_datagen_ui.py` (`:8767`) — Zero-dependency live web UIs.

---

## 3. Canonical Training Pipeline (`v3-concise-agentic-final`)

### Stage 1A — Broad Multi-Turn + Wilks-20 Loop SFT (`runs/v3_agentic_clean_v1/ckpt/step-000300`)
Trains core `L24–35` + coda `L36–37` LoRAs and `p1, p2` entry gates from scratch for `300` steps (`Golden-Val48`: `T=1: 0.31194 → T=2: 0.30613`, `loop_gain_T2 = +3.91e-4`, `state_gain_t2 = +5.65e-4`).

### Stage 1B — De-Bloated Concise Loop SFT (`runs/v3_concise_agentic_phase2b/ckpt/step-000070`)
Warmstarts from `step-000300` on `loopdata_v3_concise_agentic_v3` with all 4 anti-verbosity fixes active:
```bash
EXL3_STEM_CACHE_GB=68 ../mlx-stq-trainer/.venv/bin/python ../mlx-stq-trainer/tools/loop_sft_train.py \
  --pack ./model \
  --data ./loopdata_v3_concise_agentic_v3/rows.clean.jsonl \
  --entries ./entries_v1,./entries_v3a,./entries_v3b,./entries_v3c,./entries_v3d \
  --out ./runs/v3_concise_agentic_phase2b \
  --warmstart ./runs/v3_agentic_clean_v1/ckpt/step-000300/loop \
  --warmstart-entry-min-gs 0.015 --freeze-lora-steps 16 \
  --steps 70 --lr 2.5e-5 --entry-lr-mult 3.0 \
  --max-train-passes 3 --t2-prob 0.45 \
  --surprisal-alpha 0.0 \
  --kl-stride 0 --kl-window 128 --lam-kl 0.10 --ret-frac 0.15 \
  --anchor-dropout 0.20 --partial-anchor-dropout \
  --cot-elision-prob 0.15 --cot-elision-frac 0.20 \
  --prog-margin-w 0.15 --prog-margin-d1 0.03 --prog-margin-prev 0.015 \
  --coda-lora-layers 2 --scale 2.0
```
Achieves `12`-row `probe_val(70)`: `Stock T=1 = 0.30174 → T=2 = 0.29210 → T=3 = 0.29051` (`loop_gain_T3 = +6.06e-4`).

### Stage 2 — Monotonic Conciseness + Accuracy DPO (`runs/v3_concise_agentic_dpo_b35/step-000032`)
```bash
EXL3_TRAIN_CACHE_GB=68 ../mlx-stq-trainer/.venv/bin/python ./scripts/loop_dpo_train.py \
  --pack ./model \
  --ckpt ./runs/v3_concise_agentic_phase2b/ckpt/step-000070 \
  --dpo-pairs ./v3_traces/v3_dpo_curated_concise.jsonl \
  --entries ./entries_v1,./entries_v3a,./entries_v3b,./entries_v3c,./entries_v3d \
  --out ./runs/v3_concise_agentic_dpo_b35 \
  --steps 32 --pairs-per-step 2 --lr 1.0e-5 \
  --beta 3.5 --lam-rpo 0.35 --lam-kl 0.20 \
  --kl-window 128 --kl-stride 0 --prefer-fail --skip-init-val
```

---

## 4. High-Leverage Next Directions for Collaborating Agents

1. **Checkpoint Weight-Space Interpolation (`Phase-2B step-70` ↔ `Stage-2 DPO step-32`):**
   - `Stage-2 DPO step-32` delivered massive token & wall-clock wins (`-30.8%` tok / `-19.4%` faster wall-clock on `Hard-24`; `-38.7%` tok on `DSH+Hermes` `16/16`; `-33.9%` med tok / `-26.3%` faster med wall-clock on the first 16 `Hard-20` items; `-30.7%` med tok on `Agentic19`), but trimmed `2` hidden-test multi-turn repo fixes on `Agentic19` (`17/19` at `Step-200` → `15/19` final / `17/19` public at `DPO step-32`).
   - Evaluating `Phase-2B step-70` directly or interpolating LoRA + gate tensors `(1 - α) * step70 + α * dpo32` (`α ∈ {0.35, 0.50}`) is a zero-training way to test whether we retain `17/19` (`89.5%`) on `Agentic19` while keeping `-25%` to `-35%` conciseness!
2. **Multi-Turn Repo Bugfix Wilks-$k$ Expansion (`k >= 8`):**
   - Currently, competitive programming & math enjoy `k = 20` Wilks shortest-pass selection ($L_{(1)}$), whereas multi-turn repo tasks used `k = 2–4`. Generating `k = 8–12` clean-room `<|DSML|>` multi-turn repo trajectories (`effort = 75`, `drop_thinking = False`) and pairing `shortest_clean_pass` vs `12-turn_thrash_fail` in Stage-2 DPO will directly raise both multi-turn IQ and turn efficiency.
3. **`T=3, ω=0.30` Dedicated Inference & Calibration:**
   - On the 13-cell Ring 2 grid search, `T=3, ω=0.30` (`high`) eliminated `100%` of `64k` cap hits (`0` cap hits) and cut `Hard-20` median tokens `-15.0%` below Stock *even before* Phase-2B/DPO de-bloating. Evaluating `v3-concise-agentic-final` at `T=2, ω=0.10–0.15` and `T=3, ω=0.30` on `Hard-20` / `Agentic19` can unlock an even sharper Pareto frontier.
