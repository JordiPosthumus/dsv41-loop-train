# Looped DeepSeek-V4.1 Token Efficiency & IQ Forensics (`2026-12-06`)

**Scope:** Root-cause analysis and training/inference engineering recipe for simultaneously **increasing frontier reasoning & multi-turn agentic IQ** while **decreasing `<think>` verbosity and end-to-end TP=3 wall-clock latency** on `DeepSeek-V4.1-Flash-1017` (`sushi-dsv41-loop-v1`, 5-target `wq_a, wkv, wq_b, wo_b, w2`, core `L24–35`, coda `L36–37`, `L38–39` frozen).

---

## 1. Where the Tokens Actually Go on `lcb53 @ 64k` (`effort = 75`)

Decomposing all 53 responses of `v3-agentic-clean-step000200` (`T=2, ω=0.0`, `47/53` strict / `48/53` constructive-regraded / `49/53` 10s-regraded, `0` cap hits) with the official `DeepSeek-V4.1` tokenizer:

- **Total completion tokens (`n = 53`):** `862,323` (`mean = 16,270.2t`, `median = 14,994.0t`)
  - **Hidden `<think>` tokens:** **`831,570` (`96.43%`)** (`mean = 15,690.0t`, `median = 14,102.0t`)
  - **Emitted Python code (`content`):** **`30,700` (`3.56%`)** (`mean = 579.2t`, `median = 529.0t`)
- **Right-tail concentration:** `26 / 53` items exceeding `15k` tokens consume **`82.9%` (`714,458 / 862,323`)** of the entire benchmark's tokens, with extreme `<think> / code` ratios on solved AtCoder Hards (`arc194_e`: `237.9x`, `arc194_b`: `139.3x`, `arc196_b`: `51.3x`).

Segmenting `>15k`-token competitive programming `<think>` rollouts (`effort = 75`) at the exact offset where the final algorithm is already derived:

| `<think>` Phase (`>15k` Competitive Programming Rollouts, `effort = 75`) | Mean Share | Median Share | Mean Tokens | Forensic Mechanism |
|---|---:|---:|---:|---|
| **1. Genuine Mathematical / Algorithmic Derivation** | **`55.9%`** | **`52.9%`** | `~11,140t` | Problem modeling, pruning wrong complexity classes, proving DP / invariant. |
| **2. Redundant In-`<think>` Code Rehearsals** | **`10.1%`** | **`7.3%`** | `~2,010t` | Writing `mean = 5.2` full `import sys ... def main():` Python drafts inside `<think>` before emitting the identical code in `content`. |
| **3. Post-Derivation `"Wait..."` & Sample Re-Simulation Spiral** | **`34.0%`** | **`39.3%`** | `~6,780t` | `mean = 33.6` post-derivation `"Wait / let's double-check..."` pivots and `11.1` sample simulations *after* the working algorithm is complete. |
| **Total Post-Derivation Waste (Phase 2 + Phase 3)** | **`44.1%`** | **`47.1%`** | **`~8,790t`** | Confirmed independently by prompt-matched passing DPO pairs (`rejected_long_pass / chosen = 2.31x`, i.e. `52.1%` dispensable tokens with identical `100%` test pass rate). |

---

## 2. Four Compounding Training Causes of `<think>` Verbosity in Phase 2A

### Cause A: Unfiltered Single-Shot / Low-`k` Hard Traces Diluted Wilks Order-Statistic Selection
- **Wilks-20 (`k = 20`) traces** selected $L_{(1)} = \min_{i \in \text{pass}} L_i$, naturally filtering out post-derivation spirals (**`1.6` `"Wait"`s/trace**, `-38.2%` shorter than median passing rollouts).
- However, mixing in **anti-Wilks `>=12k` long-chain rows** (`min_tokens = 12,000`, `56–73` `"Wait"`s/trace, `200:1` think/answer ratio), **unfiltered Codeforces traces** (`16/38` rows with `7k–19.5k` tokens, `24.9%` of all `"Wait"` tokens, `20.3%` of all SFT tokens), and **`dpo_swap_map`** (which replaced 4 crisp `L_(1)` winners with `rejected_long_pass` `y-`) re-introduced post-derivation rehearsal spirals directly into supervised CE.
- Under per-row `1 / N_sup` CE normalization, a `16,500`-token spiral row gives `</think>` only `6e-5` stop weight (`27x` weaker than a crisp `600`-token proof) while spending `97%` of its gradient teaching `<think>` continuation.

### Cause B: `--surprisal-alpha 0.75 --surprisal-cap 2.5` Created a `~2.6x` Anti-Stop Gradient Tilt
In `LoopSFT._head`, detached Stock `T=1` teacher NLL $u_t = -\log P_{\text{Stock}}(y_t \mid y_{<t})$ scales supervised token weights via:

$$w_{\text{eff}, t} = \frac{m_t}{N_{\text{sup}}} \cdot \frac{1 + \alpha \min(u_t, C)}{1 + \alpha \overline{\tilde{u}}}$$

- Because DeepSeek-V4.1 precedes `</think>` with a telegraphed sign-off (`"Now, final answer.</think>"`), Stock surprisal on `</think>` is tiny ($u_{\texttt{</think>}} \approx 0.02\text{–}0.25$ nats), so dividing by the row normalization factor $1 + 0.75\overline{\tilde{u}} \approx 1.30$ **actively shrinks `w_eff[</think>]` to `~0.78x–0.85x` of uniform `1 / N_sup`**.
- Conversely, mid-chain `"Wait..."` / `"Actually..."` self-doubt onsets have high Stock surprisal ($u_t \in [1.7, 3.2]$ nats), hitting the `2.875x` raw cap (`~2.1x` normalized) — tilting token gradients **`~2.5x–2.8x` in favor of `"Wait..."` continuation over `</think>`**.

### Cause C: `--kl-stride 32` + `--kl-window 256` Clamped `<think>` & `</think>` to 1-Pass Stock `T=1`
- With `kl_on_all = True`, `--kl-stride 32` and `--kl-window 256` placed **`92.9` forward-KL anchors per row inside `<think>`** (`30.0%` of all KL positions on single-turn `sup`) and directly clamped **`51.2%` of `</think>` tokens (`86.0%` on multi-turn)** to unconditional 1-pass Stock `T=1`.
- Whenever recurrent passes ($T = 2, 3$) resolved a subproblem earlier than Pass 1 and raised $Q_{\text{Loop}}(\texttt{</think>}) > P_{\text{Stock}}(\texttt{</think>})$, forward KL penalized the early stop!
- Switching to **`--kl-stride 0 --kl-window 128`** reduces `<think>` KL positions by **`28x` (`92.9 -> 3.3` tok/row)** while keeping **`97.4%` of KL anchors strictly on the final code / answer / `<|DSML|>` readout**.

### Cause D: Unshortened `<think>` Rows Inside KL-Only Retention (`ret`)
- `ret` rows apply **zero CE (`ce_w = 0`) and `2x` KL (`w_kl = lam_kl`)** purely to anchor general calibration to Stock `T=1`.
- Including `60` unshortened `v3_stock_thinking_ret` rows (`up to 3,493t`) and `30` short-answer `v3_classic_lit_ret` rows (`100%` `</think>` clamped by `kl_window=256`) trained Pass 2/3 to match 1-pass Stock's verbose `<think>` stopping hazard.
- Switching `ret` to **100% `Direct` non-thinking rows (`--n-stock-ret 0 --n-classic-lit 0`, `--ret-frac 0.15`)** protects general chat, prose, and factual calibration while imposing **`0.0%` KL resistance against concise `<think>` termination**.

---

## 3. Wall-Clock Breakeven Law on TP=3 DGX Spark Rings (`candidate-78`)

Let $R_1$ and $R_T$ be aggregate or per-sequence decode throughput (`tok/s`) at depth $1$ and depth $T \in \{2, 3\}$ on identical hardware and KV budget. Looped inference achieves **strictly faster end-to-end wall-clock latency** ($W_T < W_1$) whenever fractional token reduction exceeds:

$$\Delta_{\text{req}}(T) = 1 - \frac{R_T}{R_1}$$

| TP=3 Spark Ring Operating Regime (`5-Target Fused MXFP8`) | Measured $R_2 / R_1$ | **`T=2` Wall-Clock Breakeven** | Measured $R_3 / R_1$ | **`T=3` Wall-Clock Breakeven** |
|---|---:|---:|---:|---:|
| **Multi-Turn Agentic Batch (`c = 8–16` solo)** | `0.823x` | **`-17.7%` tokens** *(already beaten at Step-200: `-30.4%` tokens = **`-15.4%` faster wall-clock**!)* | `0.68x` | **`-32.0%` tokens** |
| **Long-Horizon Coding Batch (`lcb53 @ 64k`, `c = 12–14` solo)** | `0.768x` | **`-23.2%` tokens** (`mean <= 13,900t`) | `0.579x` | **`-42.1%` tokens** (`mean <= 10,490t`) |
| **Per-Request Latency Under Batch Load (`c = 8–14`)** | `0.725x` | **`-27.5%` tokens** (`mean <= 13,140t`) | `0.570x` | **`-43.0%` tokens** (`mean <= 10,330t`) |

Eliminating just the `44.1%` post-derivation verification spiral on `>15k` items projects `lcb53` mean tokens from `16,270t` down to **`~10,500–12,500t` (`-31%` to `-42%` vs Stock `T=1`)**, crossing the wall-clock breakeven into net speedup while preserving full derivation depth.

---

## 4. Clean-Room Remediation Applied (`Phase-2B Concise SFT` + `Stage-2 Monotonic DPO`)

1. **Whole-Row On-Policy Dataset Surgery (`loopdata_v3_concise_agentic_v3`):**
   - `100%` Standing-Rule compliant (`effort == 75` for all thinking rows, `thinking == False` for all Direct rows, **zero** edits inside `reasoning_content`, `0` 13-gram overlap across all 5 eval benchmarks, bit-identical `Golden-Val48`).
   - Removed `v3_long_chain_verified`, `dpo_swap_map`, and upper-tail `"Wait"`/code-rehearsal spirals (`CF <= 7,000t & <= 6 Waits & <= 2 drafts`; `Math/LC <= 4,200t & <= 5 Waits`), cutting `train_sup` tokens **`-44.5%` (`1,365,101 -> 757,455`)** and restoring **`26.24%` multi-turn agentic row share (`36.07%` token share)**.
   - Set `ret` to **100% `Direct` non-thinking rows (`96` rows, `0` `<think>` rows)**.
2. **Phase-2B Loop SFT Loss & Recurrent-Carry Upgrade:**
   - `--surprisal-alpha 0.0`, `--kl-stride 0`, `--kl-window 128`, `--lam-kl 0.10`, `--ret-frac 0.15`.
   - Enabled `--anchor-dropout 0.20 --partial-anchor-dropout`, `--cot-elision-prob 0.15 --cot-elision-frac 0.20`, and `--prog-margin-w 0.15 --prog-margin-d1 0.03 --prog-margin-prev 0.015` (`--t2-prob 0.45`, `--warmstart-entry-min-gs 0.015`, `--freeze-lora-steps 16`) to maximize multi-pass `loop_gain` at both $T=2$ and $T=3$.
3. **Stage-2 Monotonic Conciseness + Accuracy DPO (`v3_dpo_curated_concise.jsonl`, `253` pairs):**
   - Contrastive `<think>`-masked length-normalized DPO + RPO + tail-only KL (`--beta 3.5 --lam-rpo 0.35 --lam-kl 0.20 --kl-window 128 --kl-stride 0 --prefer-fail`), where **100% of pairs satisfy monotonic non-bloat** (`fail` negatives selected only when `len(y-) >= 1.15 * len(y+)`, otherwise `rejected_long_pass >= 1.75x` with verified code masked out of negative DPO).

---

## 5. Controlled 13-Cell Inference Grid Search (`T × LoopCD ω × Effort`, Dedicated TP=3 Ring)

All 13 cells were evaluated **100% solo (`c = 16`)** on an identical 3× DGX Spark TP=3 ring (`candidate-78`, `KV = 3.15 GB`) using `v3-agentic-clean-step000200` prior to Phase-2B/DPO de-bloating:

| Arm (`Depth T`, `LoopCD ω`) | Effort | `Hard24` Pass | `Hard24` Mean Tok / Batch Wall | `LCB Hard20` Pass (`64k` / `<=32k`) | `Hard20` Med / p75 Tok | `Hard20` Cap Hits | `Hard20` Med Wall / Item |
|---|---|---:|---:|---:|---:|---:|---:|
| `stock_d1` (`T=1, ω=0.0`) | `off` | `21/24 (87.5%)` | `48.9t` / `7.65s` | `9/20 (45.0%)` / `45.0%` | `2,276t` / `3,332t` | `0` | `98.0s` |
| `d2_w000` (`T=2, ω=0.0`) | `off` | `21/24 (87.5%)` | `48.4t` / `8.25s` | **`11/20 (55.0%)`** / **`55.0%`** | **`1,531t` (`-32.7%`)** / `3,036t` | `1` | **`95.0s`** |
| `d2_w015` (`T=2, ω=0.15`) | `off` | `21/24 (87.5%)` | `48.5t` / `10.98s` | `10/20 (50.0%)` / `50.0%` | **`1,297t` (`-43.0%`)** / `3,296t` | `0` | **`84.6s`** |
| `d3_w030` (`T=3, ω=0.30`) | `off` | `21/24 (87.5%)` | `47.8t` / `13.86s` | **`11/20 (55.0%)`** / **`55.0%`** | `1,726t` (`-24.2%`) / `3,220t` | `0` | `124.7s` |
| `stock_d1` (`T=1, ω=0.0`) | `low` (`50`) | `23/24 (95.8%)` | `253.3t` / `27.96s` | `16/20 (80.0%)` / `75.0%` | `6,847t` / `15,490t` | `0` | `375.9s` |
| `d2_w000` (`T=2, ω=0.0`) | `low` (`50`) | `23/24 (95.8%)` | `263.6t` / `40.02s` | `16/20 (80.0%)` / `70.0%` | **`6,625t` (`-3.2%`)** / `15,577t` | `0` | `430.6s` |
| `d2_w015` (`T=2, ω=0.15`) | `low` (`50`) | `23/24 (95.8%)` | `241.2t` / `34.76s` | **`17/20 (85.0%)`** / `75.0%` | `7,250t` / `15,300t` | `1` | `471.3s` |
| `d3_w030` (`T=3, ω=0.30`) | `low` (`50`) | `23/24 (95.8%)` | `255.4t` / `48.98s` | **`17/20 (85.0%)`** / **`80.0%`** | `8,803t` / **`13,989t`** | `0` | `662.3s` |
| `stock_d1` (`T=1, ω=0.0`) | `high` (`75`) | `23/24 (95.8%)` | `413.9t` / `48.58s` | **`18/20 (90.0%)`** / `85.0%` | `11,551t` / `19,127t` | `0` | `617.2s` |
| `d2_w000` (`T=2, ω=0.0`) | `high` (`75`) | `23/24 (95.8%)` | **`329.1t` / `45.92s`** | **`18/20 (90.0%)`** / `75.0%` | **`11,201t` (`-3.0%`)** / `22,140t` | `1` | `751.6s` |
| `d2_w015` (`T=2, ω=0.15`) | `high` (`75`) | `23/24 (95.8%)` | `348.7t` / `49.55s` | `17/20 (85.0%)` / `75.0%` | `11,924t` / **`18,463t` (`-16.6%` p75)** | `1` | `753.3s` |
| `d3_w030` (`T=3, ω=0.30`) | `high` (`75`) | `23/24 (95.8%)` | `379.2t` / `81.43s` | `17/20 (85.0%)` / `75.0%` | **`9,816t` (`-15.0%` med)** / `24,271t` | **`0`** | `779.0s` |
| `d2_w000` (`T=2, ω=0.0`) | `max` (`100`) | `23/24 (95.8%)` | `471.7t` / `77.98s` | `17/20 (85.0%)` (`-5 pp`) | `13,188t` (`+17.7%` bloat) / `24,259t` | `1` | `882.3s` |

### Empirical Inference Laws
1. **`high` (`75`) strictly Pareto-dominates `max` (`100`):** `max` degraded `Hard20` accuracy by `-5.0 pp` (`90% -> 85%`) while inflating median tokens `+17.7%` and median latency `+17.4%`.
2. **`off` (non-thinking) recurrent depth is a pure Pareto win:** `d2_w000 | off` gained `+10.0 pp` on `Hard20` (`45% -> 55%`) while cutting median tokens `-32.7%` and running faster (`95.0s` vs `98.0s`).
3. **`LoopCD ω > 0` boosts `low` (`50`) IQ and suppresses tail bloat:** `d2_w015 | low` and `d3_w030 | low` both rose to `85.0%` (`+5.0 pp` over `stock_d1 | low`), while `d3_w030 | high` eliminated `100%` of `64k` cap hits (`0` cap hits) and compressed median tokens `-15.0%` below `stock_d1 | high` (`9,816t` vs `11,551t`).

