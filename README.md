# DeepSeek-V4.1-Flash Recurrent Loop Training (`dsv41-loop-train`)

Clean-room data generation, Wilks order-statistic filtering, untied `T=2` recurrent Loop SFT, `<think>`-masked Stage-2 conciseness DPO, and deterministic evaluation harnesses for **`DeepSeek-V4.1-Flash-1017`** (`sushi-dsv41-loop-v1`, MIT).

- **Published MIT Adapter Weights & `candidate-78` Fast Overlay:** [`JordiHugging/spark-ds41f-loop-adapter`](https://huggingface.co/JordiHugging/spark-ds41f-loop-adapter) (**`checkpoints/adapter-candidate-7.1`**, `checkpoints/adapter-candidate-7`, `checkpoints/adapter-candidate-6`, `overlays/candidate-78-fast/`, `checkpoints/v3-untied-t2-dpo-final`, and `checkpoints/v3-concise-agentic-final`)
- **Runtime Compatibility:** [`christopherowen/spark-ds41f` PR #1357](https://github.com/christopherowen/spark-ds41f/pull/1357) *(presently paired with the `candidate-78` branch; see [`overlays/candidate-78-fast/`](./overlays/candidate-78-fast/) for zero-rebuild drop-in fast bind mounts and opt-in `VLLM_DS41_LOOP_ANCHOR_1PASS=1` single-pass Anchor-Only execution)* and [`beamivalice/sushi`](https://github.com/beamivalice/sushi) (`--loop`)
- **Benchmark Receipts:** [`JordiPosthumus/spark-ds41f-loop-data`](https://github.com/JordiPosthumus/spark-ds41f-loop-data) *(reports model-level `Pass@1`, M3 Ultra `Golden-Val48` NLL, and `reasoning + content` token-length deltas only — no Spark wall-clock or throughput benchmarks)*

![Capability, Conciseness & Untied T=2 Loop Gain](./docs/06_untied_t2_final_scorecard.png)

---

## 1. Flagship Scorecard (`T=2, ω=0.0` vs Stock `T=1`; Token Counts = `reasoning + content`)

| Suite & Conditions | Stock `T=1` | `AC-5` (`r=32`) | `AC-6` (`r=32`, `29.96M`) | **`adapter-candidate-7.1` (`AC-7.1`, `r=64`, `61.87M`)** | Token-Length & Alignment Highlights (`AC-7.1`) |
|---|---:|---:|---:|---:|---|
| **`GroundedFaith-Hard24` (`Think` / `Direct`)** *(`temp=0, e=75/None`)* | `23/24` / `21/24` | `23/24` / `21/24` | `23/24` / `21/24` | **`24/24 (100.0%)` / `21/24 (87.5%)`** | **First `100.0%` (`0` hallucinations) on `Hard-24` Think (`63/64` Think / `59/64` Direct across `GF-64`)** |
| **`LiveCodeBench v6` `hard20_disjoint @ 64k`** *(`temp=0, max=64k, e=75`)* | `14/20 (70.0%)` | `15/20 (75.0%)` | `17/20 (85.0%)` | **`18/20 (90.0%)` *(0 caps)*** | **`+20.0 pp` over Stock, `5/5` LeetCode Hard, `15,038.7` mean tok** |
| **`LiveCodeBench v6` `lcb53 @ 64k`** *(`strict` / `regraded`)* | `42/53 (79.2%)` *(8 caps)* | `45/53` / `47/53` *(2 caps)* | `45/53` / `47/53` *(3 caps)* | **`47/53 (88.7%)` / `47/53` *(1 cap)*** | **`+9.5 pp` strict over Stock (`+2` strict over `AC-6`), `14/14` LeetCode, `8/8` Medium, caps `8 → 1`** |
| **`DSH + Hermes` 16-Task Multi-Turn** *(`temp=0, e=75`)* | `16/16 (100%)` | `16/16 (100%)` | `16/16 (100%)` | **`16/16 (100%, 0 err)`** | **New record `-39.4%` mean tok** (`1,202.2t` vs `1,983.6t`, `5.94` turns, `0` tool errors) |
| **`Agentic19` Native `<\|DSML\|>`** *(`temp=0, e=75`, `final` / `public`)* | `16/19` / `18/19` | **`18/19` / `19/19`** | `15/19` / `17/19` | **`16/19 (84.2%)` / `18/19 (94.7%)`** | **`99.48%` tool validity (`190/191`), `-32.6%` med tok** (`6,879t` vs `10,208t`) |
| **`GPQA Diamond`** *(`temp=1, top_p=1, max=64k, e=75`)* | `92.17%` *(4-ep, 7,045t)* | — | `91.79% ± 1.74%` *(4-ep, 2,012.5t med)* | **`182/198 (91.92% ± 1.94%)` *(1-ep, 1,753.5t med, 1 cap)*** | **`83/86 (96.5%)` Physics, `-16.3%` mean tok vs Stock, `-12.9%` med & `-24.2%` `p90` tok vs `AC-6`** |
| **M3 Ultra `Golden-Val48` NLL (`T=2` / `Anchor-Only`)** | `0.311941` | `0.304421` | `0.303561` | **`0.303761` / `0.303392`** | **`AC-7` SFT: `0.303520` / `0.303301` + folded FP8 `mtp.0` cosine `0.9854 → 0.9898`** |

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
