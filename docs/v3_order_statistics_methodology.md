# `v3` Methodology: Distribution-Free Order-Statistics Concise Trace Generation & Loop SFT Evolution

*Recorded for reproducibility and community learning in [`JordiPosthumus/spark-ds41f-loop-data`](https://github.com/JordiPosthumus/spark-ds41f-loop-data).*

---

## 1. Full Evolution (`v1` → `v1b` → `v2` → `v3`)

| Generation | Key Hypothesis / Change | What Worked | What We Learned / Diagnosed |
|---|---|---|---|
| **`v1`** | First clean-room MIT 5-target looped SFT (`core=L24–35`, all coda `L36–39`, `passes=3`) | Positive `T=2` loop gain (`+0.00193`), 100% MIT/Apache/CC-BY clean | All-coda LoRA stole capacity from the recurrent loop (`20.2%` state share) and degraded DSpark acceptance |
| **`v1b-coda2`** | **Readout-Layer Freeze (`--coda-lora-layers 2`, freezing `L38–39`)**, porting `@jasontitus`'s Qwen3.8 SFT-v2 insight | **4.5× jump in pure recurrent state gain** (`+0.00176` vs `+0.00039`), **`-24.9%` tokens** on 10p reasoning, **`74.5%` DSpark acceptance** (`+9.1` pts), Hourglass **`78.2` (`96.2%`)** | Only 3 passes (`T≤3`) and relatively light difficulty (`v1` `med_think = 275t`) |
| **`v2-super-coda2@600`** | **4-pass (`T={2,3,4}`)**, harder verified `loopdata_v2`, 600 steps, offline 11-arm `LoopCD-Hidden (ω)` sweep | **3.7× state gain (`+0.00260`)**, **7.2× `T=3` loop gain (`+0.00486`)**, **`+0.00802` total `T=2` gain w/ `LoopCD ω=0.25`**, `70.6%` DSpark acceptance, Hourglass **`80.1` (`98.1%`)** at `@400`, **`25/26 (96.2%)` non-cap accuracy on `all33`!** | Hit **7 × 32,768-token cap hits** on `all33` (`Effort high`), tying Stock `25/33` (`18,058t`) while behind `@jasontitus`'s `R5-A@300` (`28/33 @ 12,436t`) |
| **`v3` (This Spec)** | **Pure Stock `T=1` Order-Statistics Bottom-5% Escalation** + **Kill `--lam-stop` ratchet** + **Authentic Effort Tags + Thinking-Mode Retention** | *Generating now across dual Stock `T=1` DGX Spark rings via StarGate* | Targets **both** `>28/33` intelligence AND crisp, sub-Stock token budgets across every effort tier |

---

## 2. Forensic Root Causes Diagnosed From `v2@600`

Before designing `v3`, we audited `exl3_mlx/loop.py`, `exl3_mlx/loop_sft.py`, `tools/loop_data_build.py`, `receipts/v2_super_coda2/log.jsonl`, and our `all33` transcripts. Four concrete root causes jumped out:

1. **The One-Sided `--lam-stop 0.1` Anti-Stop Ratchet (`loop.py:468–472`):**
   - `lam_stop` applies a one-sided quadratic penalty *only* when `lp_student(</think>) > lp_teacher(</think>)`, with zero penalty for pushing `log P(</think>)` *below* Stock.
   - In `v2_super_coda2/log.jsonl`, `stop` loss dropped from `0.221` (step 3) → `0.0004` (step 296) → **exact `0.00000` on steps 596–600**. Adam solved the penalty by teaching `v2@600` to be permanently *more reluctant* than Stock to close `</think>`.
   - Live on `all33` (`Effort high`), `v2@600` had **zero** collapse issues (`25/26 = 96.2%` whenever it finished!), and `arc196_b` was mid-valid-Python-code when the 32,768-token cap cut it off.
   - **Fix in `v3`:** Set `--lam-stop 0.0 --stop-ce-mask-below 0`. Frozen readout layers (`L38–39`), `kl_on_all`, authentic effort headers, and Thinking-mode Stock retention prevent early-stop collapse without creating an anti-stop ratchet.
2. **Why We Must Keep Authentic Effort Tags (No Synthetic Relabeling):**
   - DeepSeek-V4.1 encodes `reasoning_effort` directly as a continuous system-prompt integer `1–100`:
     `Reasoning Effort: <N> (range 1-100, the higher the value, the more thorough the reasoning)` (`low=50`, `medium=high=75`).
   - During training, `kl_on_all` (`kl_window=256`) anchors the last 256 supervised tokens to the Stock `T=1` teacher running on the **same prompt header**. On short answers (`<255` tok), `kl_window=256` reaches directly onto `</think>` with `~2×` stronger gradient than CE — so synthetically relabeling an `e=25` trace as `e=75` causes the `e=75` Stock teacher to fight the concise `</think>` transition!
   - Furthermore, `loop_data_build.py` previously ignored `effort` on single-turn traces and auto-bucketed by length (`<2048 → 50`, `2048..8191 → 75`, `≥8192 → 100`).
   - **Fix in `v3`:** Preserve the **exact authentic generating effort** (`15 / 25 / 50 / 75`) in our tokenized JSONL builder, and run a dedicated ~20% native `e=75` slice so `Effort high (75)` gets its own shortest-passing examples natively without any KL clash!
3. **Thinking-Mode Retention Anchor:**
   - Previously, all 300 Stock retention rows (`--ret-frac 0.25`) stripped `<think>` (`thinking=False`), giving zero retention anchoring in Thinking mode.
   - **Fix in `v3`:** Split the 300 Stock retention rows into **150 Direct + 150 Stock Thinking (`e=50/75`)**.
4. **Pure Stock `T=1` Generator (Zero `v2` Verbosity Contamination):**
   - Generate 100% of `v3` traces using **Stock `T=1` DeepSeek-V4.1-Flash** across both DGX Spark TP3 rings via StarGate (`~600+ tok/s` aggregate with prompt-prefix caching), ensuring exact alignment with the frozen stem and `T=1` KL anchor.

---

## 3. The `v3` Core Algorithm: Ascending Effort Escalation × Distribution-Free Order Statistics

Instead of fixed-`k` rejection sampling (which undersamples hard problems and wastes cycles on easy ones), `v3` uses an **adaptive, distribution-free order-statistics stopping rule** (implemented in [`scripts/gen_v3_concise_traces.py`](../scripts/gen_v3_concise_traces.py)):

### Step A — Lowest Viable Effort Probe (80% Escalation / 20% Native `e=75`)
- **80% Escalation track:** Probe `e = 15 → 25 → 50 → 75` with `probe_k = 4` rollouts per rung (hard cap `≤ 10,000` tokens) until the lowest rung yields a verified passing trace (`≥ 2/4` required on Math at `e ≤ 25` to block lucky guesses; `≥ 1/4` on full multi-test coding harnesses).
- **Easy-Slop Auto-Filter:** If `e = 15` passes `4/4` with median `< 250` tokens, skip the problem as too trivial/memorized so training focuses purely on frontier reasoning.
- **20% Dedicated Native `e = 75` track:** Run directly at `Reasoning Effort: 75` on the hardest coding/math slice so `Effort high` trains on crisp, non-leftover native `e=75` winners.

### Step B — Order-Statistics Bottom-5th-Percentile Sampling (`m = 25` Valid Passes)
Once a problem's viable rung is identified, we keep sampling independent rollouts *at that exact rung* (with StarGate caching the shared prompt prefix across rollouts!) until we collect **$m = 25$ verified passing solutions** (or hit rollout cap `N_max = 40`):

- For any unknown continuous length distribution $F(L)$ of valid solutions, the minimum $L_{(1)} = \min(L_1, \dots, L_m)$ satisfies exact, distribution-free order-statistics bounds:
  $$\mathbb{E}\bigl[F(L_{(1)})\bigr] = \frac{1}{m + 1} = \frac{1}{26} \approx \mathbf{3.8\%}$$
  $$P\bigl(F(L_{(1)}) \le 0.05\bigr) = 1 - (1 - 0.05)^{25} = \mathbf{72.3\%}, \qquad P\bigl(F(L_{(1)}) \le 0.113\bigr) = \mathbf{95\%}$$
- We keep strictly the **shortest verified passing trace $L_{(1)}$** (with an execution-runtime tie-breaker within 10% length on coding problems to favor optimal `O(N log N)` algorithms) and record the empirical length distribution (`min_tok`, `p10_tok`, `median_tok`, `iqr_tok`, `compression_ratio`, `est_quantile`) in every row's metadata.
- **Zero synthetic rewriting, zero `<think>` editing, zero regex penalties against authentic self-correction ("Wait...", etc.).**

### Step C — Final `v3` Dataset Composition (~1,100 Platinum Rows, 100% MIT / Apache-2.0)
- **`500`** certified bottom-5% hard reasoning traces (dual 13-gram decontaminated against `1,666` benchmark items across LiveCodeBench v1–v6, HumanEval+, MBPP+): LeetCode Hard + Olympiad OpenR1-Math + MIT Procedural Finance/GameDev/Long-Ctx Repo Audits.
- **`150`** zero-CoT **`Silent Multi-Hop`** rows (forces multi-step hidden-state computation inside the loop layers).
- **`150`** concise MIT **`run_python` multi-turn agent** trajectories (preserves tool calling).
- **`300`** Stock `T=1` retention rows (**150 Direct + 150 Thinking**).

---

## 4. Live Evolution & Empirical Refinements (Wave 1 `v3a` → Wave 2 `v3b`)

Watching the live per-question histograms, scatter plots, and error rates on our Data-Gen Studio (`scripts/v3_datagen_ui.py`) revealed **six concrete empirical upgrades** that we adopted mid-flight and preserved here for posterity:

1. **Pivot to 100% Native `Reasoning Effort: 75 (high)` (`--native-high-frac 1.0`):**
   - Under the initial 80% ascending escalation (`15 → 25 → 50 → 75`), **71% of completed problems landed on `e = 15`** — a header almost nobody uses in production or benchmarks (`all33`, `JordiBench`, StarGate daily use all run at `high = 75`).
   - Meanwhile, our very first native `e = 75` problem (`arithmetic-slices-ii-subsequence`, `26/26`) compressed **`1,041t → 404t` (`-61%`)** cleanly with **zero KL conflict**.
   - Switching to **100% `Effort: 75 (high)`** concentrated 5× more bottom-5% conciseness signal onto the exact header used at inference, eliminated wasted `e = 15 / 25 / 50` probe failures, and raised pass rates on hard Olympiad math.
2. **200-Rollout Frontier Runway + Binomial Dead-Wood Guard (`--max-rollouts 200`):**
   - Fixed "Best-of-8" or a 40-rollout cap starves the exact frontier problems that matter most (e.g., on a 25%–30% pass-rate problem, 40 tries yields only ~10 passes, and Best-of-8 yields ~2 passes = 0% compression).
   - Raising `--max-rollouts 40 → 200` with a Binomial early-stop guard (`<3` passes at 50 tries or `<8` at 100 tries) let brutal frontier problems like `v3_math_03b76c2b` (**70% error rate, `26 / 86` verified passes**) reach full Wilks certification (**`2,273t → 1,344t`, `-41%`**) without stalling on broken specs.
3. **Dynamic Right-Tail Runaway Cap (Conservative Right-Censored Order Statistics) + `m = 20`:**
   - Once a problem collects `m ≥ 4` valid passes, remaining rollouts cap at `min(10240, max(2500, int(1.6 * current_median)))`, cutting ~30–40% of wasted runaway upper-tail tokens.
   - **Conservative statistical guarantee:** Because censored rollouts past `1.6×` median are excluded from `valid_toks`, *both* the displayed compression `%` (lower bound vs. Stock's true uncensored median) and the Wilks quantile bound ($\mathbb{E}[F(L_{(1)})] = \frac{1}{m + k + 1} \le \frac{1}{21} = 4.76\%$) are **strictly conservative**!
4. **Procedural Template Deduplication (`--max-per-template 2`):**
   - Auditing our `216` procedural gamedev/finance prompts revealed they were stamped from **7 base templates repeated 30–36× each** (and 5× heavier per rollout than LeetCode/Math). Deduplicating to **2 instances per template (`14` rows across all 7 real-world engineering skills)** eliminated template memorization and more than doubled fleet throughput.
5. **Classic Public-Domain Literature Concise-Prose Retention (`scripts/gen_v3_classic_lit_ret.py`):**
   - Live inspection of UltraChat thinking retention caught noisy web-scraped crystal-healing/SEO blurbs ("Smoky Quartz").
   - We built a deterministic, zero-LLM-judge close-reading factory over **17 Project Gutenberg public-domain classics** (Austen, Melville, Shelley, Douglass, Darwin, Marcus Aurelius, Bacon, Thoreau, Emerson, Dostoevsky, Dickens, George Eliot, Conrad, Montaigne, Franklin, Mill, Swift): 8 varied natural prompts, verbatim quote verification (`quote in passage`, zero hallucinated quotes), 50–165 word completeness/brevity floor, pure flowing prose (no chatbot openers or rigid `Quote:` forms), selecting shortest `<think>` of `m = 8` passes (`60` verified rows, avg `87` words, `-33.5%` tighter thinking).
6. **Zero-Cost On-Policy DPO Triplets (`v3_dpo_pairs.jsonl`) + Standalone Post-SFT Polish (`scripts/loop_dpo_train.py`):**
   - For every certified problem, we save `(chosen = L_(1), rejected_long_pass = L_(m), rejected_fail = longest_clean_fail)` at **zero extra GPU cost**.
   - Built standalone `scripts/loop_dpo_train.py` (zero modifications to upstream `mlx-stq-trainer`), implementing **length-normalized DPO + RPO (`chosen_ce`) + sparse top-k KL** using the frozen Stock `T=1` teacher (`LoopModel.teacher_states`) as $\pi_{\text{ref}}$ for free — enabling clean head-to-head A/B comparison of **pure Wilks SFT** vs **Wilks SFT + Post-SFT DPO**.

### Wave 1 (`loopdata_v3a`) Empirical Snapshot & `v4` Trainer Integration
- **`803` rows total** (`203` pure `Effort: 75` Wilks + `150` Silent Multi-Hop + `150` concise MIT agent + `60` Classic Literature + `90` clean practical UltraChat Thinking + `150` Direct; **`803 / 803` clean, `0` dropped** across 1,597 benchmark items via official `tools/loop_decontam.py`).
- **Length profile:** median **`1,056t`**, p90 **`2,710t`**, max **`6,880t`** (down from `19,755t` in `v2`; top-5 longest traces audited at `0.98–1.00` unique-line ratio, zero repetition crud).
- **DPO contrast (`172` triplets):** `rejected_long_pass / chosen` median **`2.54×`** (mean `3.37×`); `rejected_fail / chosen` (`101` pairs) median **`2.99×`**.
- **Training recipe (synced to `@jasontitus` `mlx-stq-trainer@9b179c6`):** `--sushi-compat` (Open-Channel `entry.b` init, 100% compatible with `spark-ds41f:candidate-78`), `--freeze-lora-steps 50`, `--anchor-dropout 0.15`, `--coda-lora-layers 2`, `--lam-stop 0.0 --stop-ce-mask-below 0`, `EXL3_TRAIN_CACHE_GB=64`, followed by 80-step post-SFT DPO polish.

---

## 5. Relationship to Prior Work
- **Related methods:** Shortest-of-N Rejection Sampling Fine-Tuning (RFT), Kimi k1.5 *Long2Short*, O1-Pruner, Length-Conditioned RLVR (L1 / GRPO length rewards), and Iterative Reasoning Preference Optimization (Pang et al., 2024).
- **Distinctive contributions here:** (1) replacing fixed-`k` sampling with an **adaptive, distribution-free order-statistics stopping rule (`m` valid passes)** plus **conservative right-tail censoring** that certifies an empirical bottom-5% length quantile per problem regardless of pass rate; (2) pairing 100% authentic `Effort: 75` bottom-5% SFT with **zero-cost prompt-matched on-policy DPO triplets** (`L_(1)` vs `L_(m)` / longest fail) and **verbatim-quote-verified public-domain literature retention** specifically for recurrent-depth looped transformers (`mlx-stq-trainer`).

---

## 6. Attribution
- **Jason Titus (`@jasontitus`):** Recurrent-depth DeepSeek-V4.1 loop architecture, `mlx-stq-trainer` (`v4` Open-Channel `--sushi-compat`, `--freeze-lora-steps`, `--anchor-dropout`, `--coda-lora-layers 2`), `LoopCD-Hidden`, and `dsv41-loop-eval`.
- **Christopher Owen (`@christopherowen`):** `spark-ds41f` fused CUDA/TileLang runtime for DGX Spark TP3.
- **Jordi Posthumus (`@JordiPosthumus`):** Distribution-free bottom-5th-percentile order-statistics strategy, conservative right-tail censoring, public-domain classic literature concise-prose retention, zero-cost on-policy DPO triplet harvesting, dual-ring StarGate orchestration, and clean-room MIT dataset suite.
