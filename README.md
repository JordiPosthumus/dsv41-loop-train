# DeepSeek-V4.1-Flash Recurrent Loop Training (`dsv41-loop-train`)

Clean-room data generation, Wilks order-statistic filtering, untied `T=2` recurrent Loop SFT, `<think>`-masked Stage-2 conciseness DPO, and deterministic evaluation harnesses for **`DeepSeek-V4.1-Flash-1017`** (`sushi-dsv41-loop-v1`, MIT).

- **Published MIT Adapter Weights:** [`JordiHugging/spark-ds41f-loop-adapter`](https://huggingface.co/JordiHugging/spark-ds41f-loop-adapter) (`checkpoints/v3-untied-t2-dpo-final` & `checkpoints/v3-concise-agentic-final`)
- **Runtime Compatibility:** [`christopherowen/spark-ds41f` PR #1357](https://github.com/christopherowen/spark-ds41f/pull/1357) *(presently paired with the `candidate-78` branch)* and [`beamivalice/sushi`](https://github.com/beamivalice/sushi) (`--loop`)
- **Benchmark Receipts:** [`JordiPosthumus/spark-ds41f-loop-data`](https://github.com/JordiPosthumus/spark-ds41f-loop-data) *(reports model-level `Pass@1`, M3 Ultra `Golden-Val48` NLL, and reasoning/output token-length deltas only — no Spark wall-clock or `tok/s` claims)*

![Capability, Conciseness & Untied T=2 Loop Gain](./docs/06_untied_t2_final_scorecard.png)

---

## 1. Flagship Scorecard (`T=2, ω=0.0` vs Stock `T=1`)

| Suite | Stock `T=1` | `v3-concise-agentic-final` | **`v3-untied-t2-dpo-final`** | Token-Length Delta (`Untied` vs `Stock`) |
|---|---:|---:|---:|---:|
| **`Agentic19` Native `<\|DSML\|>`** (`final` / `public`) | `16/19 (84.2%)` / `17/19` | `15/19 (78.9%)` / `17/19` | **`18/19 (94.7%)` / `19/19 (100%)`** | **`-31.4%` med** (`6,998t` vs `10,208t`), **`-25.3%` mean** |
| **`DSH + Hermes` 16-Task Multi-Turn** | `16/16 (100%)` | `16/16 (100%)` | **`16/16 (100%)`** | **`-31.8%` mean** (`1,353.8t` vs `1,983.6t`) |
| **`GroundedFaith-64` (`Direct` / `Think`)** | `58/64` / `63/64` | `58/64` / **`63/64`** | **`59/64`** / `62/64` | **`-29.5%` `Hard-24` Think tok** (`292.0t` vs `413.9t`) |
| **`LiveCodeBench v6` `lcb53 @ 64k`** *(regraded / strict)* | `42/53 (79.2%)` *(8 caps)* | **`49/53 (92.5%)` / `48/53`** *(1 cap)* | **`47/53 (88.7%)` / `45/53`** *(2 caps)* | **`LeetCode 14/14`, `Medium 8/8`, `r13 13/13`, `all33 32/33`** (`-13.6%` passed mean tok; `-23.5%` med tok on `v3-concise`) |
| **M3 Ultra `Golden-Val48` `loop_gain_T2`** | `0.00000` (`NLL 0.31194`) | — | **`+0.00204` DPO / `+0.00256` SFT** (`NLL 0.30442`) | **`6.54×` SFT / `5.23×` DPO** true recurrent loop gain vs tied `step-000300` (`+0.00039`) |

---

## 2. Canonical Untied `T=2` Pipeline (`scripts/run_untied_t2_victory_train.py`)

1. **Build Wait-Density & Stratified Pareto Dataset + Curated `<think>`-Masked DPO Pairs:**
   ```bash
   python3 scripts/build_concise_sft_and_dpo_v4.py
   ```
   Produces `loopdata_v3_untied_pareto_v4/rows.clean.jsonl` (`790` clean rows, `0` 13-gram benchmark overlap) and `v3_traces/v3_dpo_untied_pareto_v4.jsonl` (`200` cached monotonic DPO pairs).
2. **Run Dedicated `T=2` Untied Stem SFT + `<think>`-Masked Multi-Turn DPO + Sushi Export:**
   ```bash
   python3 scripts/run_untied_t2_victory_train.py
   ```
   - **Stage-1B' Untied `T=2` SFT:** `--max-train-passes 2 --warmstart-entry-min-gs 0.0` preserves signed `entry.p1.gs` contrast channels and dedicates `core_lora` (`L24–35`) + `coda_lora` (`L36–37`, `L38–39` frozen) exclusively to `T=2`.
   - **Stage-2B' `<think>`-Masked DPO:** `scripts/loop_dpo_train.py` (`--beta 1.6 --lam-rpo 0.65 --lam-kl 0.25`) masks length-contrastive DPO losses strictly onto `think_spans` so valid `<|DSML|>` tool-call syntax and verified code are never penalized.

---

## 3. Repository Guide

- [AGENTS.md](./AGENTS.md) & [STANDING_RULES.md](./STANDING_RULES.md) — Mandatory invariants (`effort = 75` for `<think>`, `enable_thinking = False` for Direct, `drop_thinking = False` multi-turn fidelity, `0` private data, `0` 13-gram overlap).
- [docs/CONCISE_LOOP_LEARNINGS_2026-12-06.md](./docs/CONCISE_LOOP_LEARNINGS_2026-12-06.md) — `<think>` verbosity forensics, untied `T=2` findings, and effort/`LoopCD` laws.
- [docs/v3_order_statistics_methodology.md](./docs/v3_order_statistics_methodology.md) — Wilks $L_{(1)} = \min_{i \in \text{pass}} L_i$ shortest-verified-pass sampling theory.
- `scripts/live_dashboard.py` (`:8765`) & `scripts/v3_datagen_ui.py` (`:8767`) — Live training & data-generation dashboards (supports `passes=2` untied SFT and Stage-2 DPO).

## License

MIT License (see [LICENSE](./LICENSE)).
