# DeepSeek-V4.1-Flash Recurrent Loop Training (`dsv41-loop-train`)

Clean-room data generation, Wilks order-statistic filtering, untied `T=2` recurrent Loop SFT, `<think>`-masked Stage-2 conciseness DPO, and deterministic evaluation harnesses for **`DeepSeek-V4.1-Flash-1017`** (`sushi-dsv41-loop-v1`, MIT).

- **Published MIT Adapter Weights & `candidate-78` Fast Overlay:** [`JordiHugging/spark-ds41f-loop-adapter`](https://huggingface.co/JordiHugging/spark-ds41f-loop-adapter) (`checkpoints/adapter-candidate-6`, `overlays/candidate-78-fast/`, `checkpoints/v3-untied-t2-dpo-final`, and `checkpoints/v3-concise-agentic-final`)
- **Runtime Compatibility:** [`christopherowen/spark-ds41f` PR #1357](https://github.com/christopherowen/spark-ds41f/pull/1357) *(presently paired with the `candidate-78` branch; see [`overlays/candidate-78-fast/`](./overlays/candidate-78-fast/) for zero-rebuild drop-in fast bind mounts)* and [`beamivalice/sushi`](https://github.com/beamivalice/sushi) (`--loop`)
- **Benchmark Receipts:** [`JordiPosthumus/spark-ds41f-loop-data`](https://github.com/JordiPosthumus/spark-ds41f-loop-data) *(reports model-level `Pass@1`, M3 Ultra `Golden-Val48` NLL, and `reasoning + content` token-length deltas only — no Spark wall-clock or throughput benchmarks)*

![Capability, Conciseness & Untied T=2 Loop Gain](./docs/06_untied_t2_final_scorecard.png)

---

## 1. Flagship Scorecard (`T=2, ω=0.0` vs Stock `T=1`; Token Counts = `reasoning + content`)

| Suite & Conditions | Stock `T=1` | `v3-concise-agentic-final` | `v3-untied-t2-dpo-final` (`AC-5`) | **`adapter-candidate-6` (`AC-6`)** | Token-Length & Alignment Highlights |
|---|---:|---:|---:|---:|---|
| **`GPQA Diamond` (`198×4=792`)** *(`temp=1, top_p=1, max=64k, e=75`)* | `92.17%` | — | — | **`91.79% ± 1.74%`** (`174/198` `4/4`, `90.91%` `≥3/4`) | **`-18.1%` mean tok** (`5,768.6t` vs `7,045t`; `2,012.5t` med, `3/792` caps) |
| **`DSH + Hermes` 16-Task Multi-Turn** *(`temp=0, e=75`)* | `16/16 (100%)` | `16/16 (100%)` | `16/16 (100%)` | **`16/16 (100%)`** | **`-33.5%` mean tok on `AC-6`** (`1,319.9t` vs `1,983.6t`, `0` batch violations) |
| **`GroundedFaith-64` (`Direct` / `Think`)** *(`temp=0, e=None/75`)* | `58/64` / `63/64` | `58/64` / **`63/64`** | **`59/64`** / `62/64` | **`59/64`** / `62/64` | **`-29.5%` `AC-5` / `-12.6%` `AC-6`** `Hard-24` Think tok (`+1.6 pp` Direct over Stock) |
| **`LiveCodeBench v6` `lcb53 @ 64k`** *(`temp=0, max=64k, e=75`, regraded / strict)* | `42/53 (79.2%)` *(8 caps)* | **`49/53 (92.5%)` / `48/53`** *(1 cap)* | `47/53 (88.7%)` / `45/53` *(2 caps)* | **`47/53 (88.7%)` / `45/53`** *(3 caps)* | **`+9.5 pp` (`AC-5/6`) to `+13.3 pp` (`v3-concise`)** over Stock `T=1` |
| **`Agentic19` Native `<\|DSML\|>`** *(`temp=0, e=75`, `final` / `public`)* | `16/19 (84.2%)` / `17/19` | `15/19` / `17/19` | **`18/19 (94.7%)` / `19/19 (100%)`** | `15/19` / `17/19` (`98.99%` tool valid) | **`-31.4%` med tok on `AC-5`** (`6,998t` vs `10,208t`) |
| **M3 Ultra `Golden-Val48` `T=2` NLL** | `0.311941` | `0.3061` | `0.304421` (`5.23×` loop gain) | **`0.303561`** (`v5-sft156 = 0.303485`) | **`-0.008380` nats vs Stock `T=1`** + folded FP8 `mtp.0.main_proj` cosine `0.9861 → 0.9901` |

---

## 2. Canonical Full-Epoch Untied `T=2` + Folded FP8 `DSpark` MTP Pipeline (`AC-6` & `AC-7` Rank Expansion)

1. **Build Wait-Density & Stratified Pareto Dataset + Curated `<think>`-Masked DPO Pairs:**
   ```bash
   python3 scripts/build_concise_sft_and_dpo_v4.py
   ```
   Produces `loopdata_v3_untied_pareto_v4/rows.clean.jsonl` (`790` clean rows, `0` 13-gram benchmark overlap) and `v3_traces/v3_dpo_untied_pareto_v4.jsonl`.
2. **Run Full-Epoch Dedicated `T=2` Untied Stem SFT + Calibrated `<think>`-Masked DPO + Post-`main_norm` Chordal FP8 `mtp.0.main_proj` Alignment:**
   ```bash
   python3 scripts/run_untied_t2_fullepoch_v5.py
   python3 scripts/run_ac6_gate_and_stage2_v5.py
   python3 scripts/refit_mtp_main_proj_chordal.py --promote-into exports/adapter-candidate-6 ...
   ```
   - **Full-Epoch Untied `T=2` SFT (`156` steps):** `--max-train-passes 2 --warmstart-entry-min-gs 0.0` preserves signed `entry.p1.gs` contrast channels and dedicates `core_lora` (`L24–35`) + `coda_lora` (`L36–37`, `L38–39` frozen) exclusively to `T=2`, reaching `0.303485` `Golden-Val48` NLL.
   - **Calibrated `<think>`-Masked DPO (`step-000018`, `0.303561`):** `scripts/loop_dpo_train.py` masks length-contrastive DPO losses strictly onto `think_spans` while filtering `<1,800`-token hard competitive-coding brevity pairs.
   - **Zero-Overhead Block-32 FP8 `DSpark` `mtp.0.main_proj` Sidecar:** `scripts/refit_mtp_main_proj_chordal.py` aligns `mtp.0.main_proj` against `T=2` hidden states (`0.9861 → 0.9901` held-out post-RMSNorm cosine, `KL = 0.000`).
   - **`Net2WiderLoRA` `0`-ULP Rank Expansion (`AC-6 → AC-7`):** `scripts/expand_adapter_rank_warmstart.py` expands `(lora_rank=32, entry_rank=64) → (64, 128)` with exact `0.00000000` Step-0 functional identity.

---

## 3. Repository Guide

- [AGENTS.md](./AGENTS.md) & [STANDING_RULES.md](./STANDING_RULES.md) — Mandatory invariants (`effort = 75` for `<think>`, `enable_thinking = False` for Direct, `drop_thinking = False` multi-turn fidelity, `0` private data, `0` 13-gram overlap).
- [docs/CONCISE_LOOP_LEARNINGS_2026-12-06.md](./docs/CONCISE_LOOP_LEARNINGS_2026-12-06.md) — `<think>` verbosity forensics, untied `T=2` findings, and effort/`LoopCD` laws.
- [docs/v3_order_statistics_methodology.md](./docs/v3_order_statistics_methodology.md) — Wilks $L_{(1)} = \min_{i \in \text{pass}} L_i$ shortest-verified-pass sampling theory.
- `scripts/live_dashboard.py` (`:8765`) & `scripts/v3_datagen_ui.py` (`:8767`) — Live training & data-generation dashboards (supports `passes=2` untied SFT and Stage-2 DPO).

## License

MIT License (see [LICENSE](./LICENSE)).
