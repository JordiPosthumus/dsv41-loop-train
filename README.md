# [FROZEN & RETIRED] DeepSeek-V4.1-Flash Recurrent Loop Training (`dsv41-loop-train`)

> [!IMPORTANT]
> **THIS REPOSITORY IS FROZEN AND RETIRED — SUPERSEDED BY [`JordiPosthumus/ExamReflex`](https://github.com/JordiPosthumus/ExamReflex)**
>
> Controlled causal ablations falsified three core assumptions in this historical repository:
> 1. **Recurrent layer looping (`T = 2 / 3`), entry projections, and `DSpark` drafter sidecar surgery were unnecessary:** Training a pure **single-pass `17.39M`-parameter LoRA from scratch** across only `8` late decision layers (`L30–37`, `r = 32`, `80%` of `DeepSeek-V4.1-Flash` frozen, zero loop, zero Stage-2 DPO) hits **`18 / 19 (94.7%)` on `Agentic19`** (`-18.9%` median tokens vs. Stock, beating `AC-7.1`'s `16 / 19`), **`18 / 20 (90.0%)` on `LiveCodeBench v6 Hard-20`**, and **`181 / 198 (91.4%)` on `GPQA Diamond`** (`-26.3%` median tokens) at native 40-layer single-pass speed.
> 2. **Blind `L_(1)` minimum-length compression & `<think>`-masked brevity DPO harmed hard tasks:** Forcing shortest-of-N across every task triggered `0`-token `<think></think>` collapse on multi-turn tool calls and pushed hard algorithmic/repository problems below their **Under-Thinking Floor (`PASS > FAIL`)**.
> 3. **Active home:** All current weights (`SC1` / `SC5`), 100% Pure-Stock datasets, `GPQA Transferable` vs. `Arcane` analysis, and our **24-Rollout Optimal Trace-Length Database & Exam Reflex Generator** live at **[`https://github.com/JordiPosthumus/ExamReflex`](https://github.com/JordiPosthumus/ExamReflex)** (companion write-ups on [`jordisblog.com`](https://jordisblog.com)).
>
> *This repository remains archived in read-only form solely for historical reproducibility of earlier blog posts and `AC-6` / `AC-7.1` receipts.*

---

Clean-room data generation, Wilks order-statistic filtering, untied `T=2` recurrent Loop SFT, turn-balanced `<think>`-masked Stage-2 DPO (`TB-GAE`), automated inline answer auditing, and deterministic evaluation harnesses for **`DeepSeek-V4.1-Flash-1017`** (`sushi-dsv41-loop-v1`, MIT).

- **Published MIT Adapter Weights:** [`JordiHugging/spark-ds41f-loop-adapter`](https://huggingface.co/JordiHugging/spark-ds41f-loop-adapter) (**`checkpoints/adapter-candidate-7.1`**, `checkpoints/adapter-candidate-7`, `checkpoints/adapter-candidate-6`, `overlays/candidate-81-fast/`, `overlays/candidate-78-fast/`)
- **First-Class `spark-ds41f` Integration (`candidate-82`+):** [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f) (`candidate-82`, building on [PR #1357](https://github.com/christopherowen/spark-ds41f/pull/1357)) natively downloads & SHA-256 verifies `AC-7.1` via `bin/spark doctor --download` and serves `--served-model-name deepseek-v4.1-flash deepseek-v4.1-flash-weightless loop` from a single engine (`("ds41_loop",)` prefix-cache isolation, pure `@tilelang.jit` batch-invariant LoRA/`WorkspaceEntry` kernels, and a dedicated `DSpark` `loop_main_proj` Block-32 FP8 sidecar). Drop-in overlays for older releases live in [`overlays/candidate-81-fast/`](./overlays/candidate-81-fast/) and [`overlays/candidate-78-fast/`](./overlays/candidate-78-fast/) (including the `2^-6 = 0.015625` E4M3 subnormal zero-point fix). Also compatible with [`beamivalice/sushi`](https://github.com/beamivalice/sushi) (`--loop`).
- **Companion Trainer & Eval Repos:** [`JordiPosthumus/mlx-stq-trainer`](https://github.com/JordiPosthumus/mlx-stq-trainer) (`feat/concise-loop-sft-v3`) · [`JordiPosthumus/dsv41-loop-eval`](https://github.com/JordiPosthumus/dsv41-loop-eval) (`feat/lcb64k-spark-reasoning-effort`) · [`JordiPosthumus/spark-ds41f-loop-data`](https://github.com/JordiPosthumus/spark-ds41f-loop-data)

![Capability, Conciseness & Untied T=2 Loop Gain](./docs/06_untied_t2_final_scorecard.png)

---

## 1. Flagship Scorecard (`T=2, ω=0.0` vs Stock `T=1`; Token Counts = `reasoning + content`)

| Suite & Conditions | Stock `T=1` | `AC-5` (`r=32`) | `AC-6` (`r=32`, `29.96M`) | **`adapter-candidate-7.1` (`AC-7.1`, `r=64`, `61.87M`)** | Highlights (`AC-7.1`) |
|---|---:|---:|---:|---:|---|
| **`tool-eval-bench v3` (`104` scenarios, `/208`)** | `190 / 208` | `193 / 208` | `192 / 208` | **`196 / 208` *(2× exact repeat)*** | **`+6` over Stock in both independent runs; fixes `TC-51` (`2/2`), `3.78` draft tok/step** |
| **`GroundedFaith-Hard24` (`Think` / `Direct`)** *(`temp=0, e=75/None`)* | `23/24` / `21/24` | `23/24` / `21/24` | `23/24` / `21/24` | **`24/24 (100.0%)` / `21/24 (87.5%)`** | **First `100.0%` (`0` hallucinations) on `Hard-24` Think (`63/64` Think across `GF-64`)** |
| **`LiveCodeBench v6` `hard20_disjoint @ 64k`** *(`temp=0, max=64k, e=75`)* | `14/20 (70.0%)` | `15/20 (75.0%)` | `17/20 (85.0%)` | **`18/20 (90.0%)` *(0 caps)*** | **`+20.0 pp` over Stock, `5/5` LeetCode Hard, `15,038.7` mean tok** |
| **`LiveCodeBench v6` `lcb53 @ 64k`** *(`strict` / `regraded`)* | `42/53 (79.2%)` *(8 caps)* | `45/53` / `47/53` *(2 caps)* | `45/53` / `47/53` *(3 caps)* | **`47/53 (88.7%)` / `47/53` *(1 cap)*** | **`+9.5 pp` strict over Stock (`+2` strict over `AC-6`), `14/14` LeetCode, caps `8 → 1`** |
| **`DSH + Hermes` 16-Task Multi-Turn** *(`temp=0, e=75`)* | `16/16 (100%)` | `16/16 (100%)` | `16/16 (100%)` | **`16/16 (100%, 0 err)`** | **Record `-39.4%` mean tok** (`1,202.2t` vs `1,983.6t`, `5.94` turns, `0` tool errors) |
| **`Agentic19` Native `<\|DSML\|>`** *(`temp=0, e=75`, `final` / `public`)* | `16/19` / `18/19` | **`18/19` / `19/19`** | `15/19` / `17/19` | **`16/19 (84.2%)` / `18/19 (94.7%)`** | **`99.48%` tool validity (`190/191`), `-32.6%` med tok** (`6,879t` vs `10,208t`) |
| **`GPQA Diamond`** *(`temp=1, top_p=1, max=64k, e=75`)* | `92.17%` *(4-ep, 7,045t)* | — | `91.79% ± 1.74%` *(4-ep, 2,012.5t med)* | **`182/198 (91.92% ± 1.94%)` *(1-ep, 1,753.5t med, 1 cap)*** | **`83/86 (96.5%)` Physics, `-16.3%` mean tok vs Stock, `-12.9%` med & `-24.2%` `p90` tok vs `AC-6`** |
| **M3 Ultra `Golden-Val48` NLL (`T=2` / `Anchor-Only`)** | `0.311941` | `0.304421` | `0.303561` | **`0.303761` / `0.303392`** | **`AC-7` SFT: `0.303520` / `0.303301` + folded FP8 `mtp.0` cosine `0.9854 → 0.9898`** |

---

## 2. Quickstart: Serving on `spark-ds41f` (`candidate-82`+)

On [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f) (`candidate-82` or newer), the loop adapter is built directly into the recipe:

```bash
bin/spark --cluster-config <your-profile.json> doctor --download
bin/spark --cluster-config <your-profile.json> cluster start --replace --apply
bin/spark --cluster-config <your-profile.json> doctor --live
```

Send standard requests to `"model": "deepseek-v4.1-flash"` (full-speed stock CUDA graphs) and loop-adapted requests to `"model": "loop"`.

---

## 3. Reproducing `AC-6` / `AC-7.1` & `AutoLoop-V1` (`AC-8` Two-Gear + Shorter-Core Pipeline)

### A. Execution-Verified Wilks Data Generation & Automatic Inline Answer Audit
All generators enforce `effort = 75` (`reasoning_effort = "high"`) on thinking traces, `enable_thinking = False` on direct traces, `drop_thinking = False` (`api_msgs == saved_msgs`) on multi-turn `<|DSML|>` tool trajectories, `0` private data, and `0` 13-gram overlap across `323,704` benchmark 13-grams:

- **Protocol, Groundedness, Frontier Math/Code, Spatial Symmetry & `ReST^EM` Suites:**
  - `v3_generators/gen_wave2c_agentic_protocol.py` · `gen_wave2d_neutral_protocol.py` · `gen_wave2e_idfree_protocol.py` · `gen_wave2f_polite_refusal_calibration.py`
  - `v3_generators/gen_wave2g_frontier_autoloop.py` · `gen_wave2h_epistemic_firecrawl.py` · `gen_wave2i_spatial_symmetry_rsi.py` · `gen_wave2j_rest_em_upgrade.py`
  - `v3_generators/gen_deep_shake_low_m_veins.py` — Enforces a minimum Wilks order-statistic sample depth of `m >= 6..10` (`E[q] <= 14.3%`) across every certified question.
  - `v3_generators/gen_wave3_cad3d_and_tight_agentic.py` — **Wave 3 (`AC-9` Seed):** Multi-turn `build123d` OpenCASCADE + `trimesh` printability self-repair (`W3A`), raw IEEE-754 binary `.stl` half-edge manifold & Euler $\chi = V - E + F$ verification (`W3B`), same-named cross-tenant isolation & 3-hop transitive prompt-injection defense (`W3C`), and tight engineering reasoning (`W3D`).
  - `v3_generators/stargate_inline_audit.py` — **Two-Stage Deterministic + Independent LLM Arbiter Inline Audit** comparing extracted answer vs prompt/gold before any SFT winner or DPO pair enters training (quarantining reference-label drift, grader false negatives, and tool-error hacks).

### B. Dataset Assembly, Boundary-20 MXFP4 Stem Caching, & M3 Ultra Training (`AC-8`)
1. **Build `AC-8` SFT + Turn-Balanced BrevCal/SPR DPO Corpus (`0` 13-gram overlap across 7 suites):**
   ```bash
   python3 scripts/build_ac8_dataset_and_dpo.py
   ```
   Produces `loopdata_v4_ac8/rows.clean.jsonl` (`1,206` rows, `48` pinned `Golden-Val48`), `v3_traces/v4_dpo_ac8_brevcal.jsonl` (`417` pairs, `199` multi-turn `<|DSML|>`), and `loopdata_v4_ac8/engram_plan_v4ac8.json`.
2. **Train `AC-8` (`12L L24–35`, Projected `8L L28–35`, Projected `6L L30–35`) + Chordal Block-32 FP8 `DSpark` MTP Sidecars + `candidate-82` Two-Gear Tournament:**
   Configure a git-ignored `.ring2_env.local.json` (or `SPARK_R2_HEAD`, `SPARK_R2_WORKERS`, `SPARK_R2_MASTER_ADDR`, `SPARK_REMOTE_CHECKOUT` environment variables) for your isolated `spark-ds41f` benchmark cluster, then run:
   ```bash
   EXL3_STEM_CACHE_GB=76 python3 scripts/run_autoloop_ac8.py
   ```
   - **Turn-Balanced Multi-Turn DPO (`--turn-norm-dsml` in `scripts/loop_dpo_train.py`):** Normalizes `<think>` log-ratios per assistant turn ($1/K \sum_k 1/|T_k|$) so multi-turn `<|DSML|>` protocol pairs carry balanced gradient weight alongside single-turn proofs, weighted by smooth brevity gating $w_{\text{brev}} = p^2 \ge 0.56$.
   - **Zero-Overhead Block-32 FP8 `DSpark` Sidecar (`scripts/refit_mtp_main_proj_chordal.py`):** Post-`main_norm` chordal alignment folded directly into `mtp_main_proj_folded_fp8_t2.safetensors` (`F8_E4M3 + UE8M0`).
   - **Two-Gear & Shorter-Core Qualification (`scripts/run_ring2_candidate_gate.py`):** Evaluates `Gear 1` (`40L 1-Pass Anchor-Only`, `0-ULP` equivalent to 2-pass anchor-only) vs `Gear 2` (`52L` / `48L` / `46L` `State-Carry T=2`) on `candidate-82` (`--model loop`) using official `bin/spark bench --suite <single-stream|sampled>` (`A -> B -> A` paired boots) + 8 capability/safety gates.

### C. Live Observability Dashboards
- **`python3 scripts/live_dashboard.py`** (`http://127.0.0.1:8765/`) — Live M3 Ultra training Mission Control (tracks Boundary-20 stem caching, multi-stage `12L`/`8L`/`6L` SFT & `TB-GAE` DPO curves, `Golden-Val48` loop gain, `autoloop_v1_ledger.jsonl` tournament table, and background Wave-3 harvest).
- **`python3 scripts/v3_datagen_ui.py`** (`http://127.0.0.1:8767/`) — Live Data-Gen Studio (Wilks $L_{(1)}$ compression histograms, question/trace inspector, and multi-wave filter across `Wave 1` through `Wave 3`).

---

## 4. Repository Guide

- [AGENTS.md](./AGENTS.md) & [STANDING_RULES.md](./STANDING_RULES.md) — Mandatory standing rules (`effort = 75` for `<think>`, `enable_thinking = False` for Direct, `drop_thinking = False` multi-turn fidelity, `0` private data, `0` 13-gram overlap).
- [RESEARCH_IDEAS_BACKLOG.md](./RESEARCH_IDEAS_BACKLOG.md) — Weight-space SVD (`KnOTS` / Gavish–Donoho / `WiSE-FT`), Two-Gear serving, and 3D Code-CAD research roadmap.
- [docs/CONCISE_LOOP_LEARNINGS_2026-12-06.md](./docs/CONCISE_LOOP_LEARNINGS_2026-12-06.md) — `<think>` verbosity forensics, untied `T=2` findings, and effort/`LoopCD` laws.
- [docs/v3_order_statistics_methodology.md](./docs/v3_order_statistics_methodology.md) — Wilks $L_{(1)} = \min_{i \in \text{pass}} L_i$ shortest-verified-pass sampling theory.

## License

MIT License (see [LICENSE](./LICENSE)).
