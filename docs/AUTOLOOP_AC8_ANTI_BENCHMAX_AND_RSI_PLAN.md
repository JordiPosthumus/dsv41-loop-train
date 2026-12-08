# AutoLoop `AC-8` Blueprint: Anti-Benchmaxing Constitution + `Terminal-RSI` (`arXiv:2610.22192`) Adaptations

Saved: `2026-12-08` (for execution immediately after `AC-7.1` promotion & `candidate-81` Blue-Green bake).

---

## 1. Five Hard Anti-Benchmaxing Rules (Non-Negotiable)

1. **Never Train on Benchmark Formats or Grader Schemas:**
   - Zero `A/B/C/D` multiple-choice training rows, zero `GroundedFaith` `{"status": "NOT_IN_TEXT"}` JSON-enum templates, and zero competitive-programming boilerplate cloning. All new tasks use open-ended natural prompts.
2. **Train Domain-Agnostic Meta-Cognitive Habits:**
   - Focus strictly on transferable reasoning & execution habits: early sunk-cost dead-end pivoting (`~5k` vs `40k` tokens), difficulty-calibrated brevity (`w_brev = p_pass^2`), causal multi-turn tool ordering, and primary-source verification.
3. **Only Fill True Broad Curriculum Blind Spots (`0` 13-Gram Overlap across all 7 suites):**
   - Address `0.00%` open-ended 3D spatial geometry / `O(3)` symmetry / graph-conservation / natural-science modeling coverage using pure mathematical/physical derivations verified deterministically in Python (`numpy`, `networkx`, `sympy`, `scipy`).
4. **Blind Holdouts (`Hourglass` / `JordiBench` + Live StarGate Feel) & Strong Stock-KL Anchor (`lam_kl = 0.20–0.30`):**
   - Never inspect `Hourglass` prompts when designing data; maintain tight KL proximity to Stock DeepSeek-V4.1-Flash.
5. **Symmetric Frozen Graders:**
   - Never tweak benchmark verifiers to flip individual misses; any pure parser bug fix must re-score all historical arms (`Stock`, `AC-6`, `AC-7`, `AC-7.1`, `AC-8`) identically.

---

## 2. Three Critic-Free Mechanisms Adapted from `Terminal-RSI` (`arXiv:2610.22192`)

*(Skipping full dual-model Actor-Critic PPO `RPR` to preserve 512 GiB M3 Ultra Boundary-20 stem-cached efficiency.)*

1. **`Success-Prioritized Reward (SPR)` Two-Tier DPO Negative Pairing (Multi-Turn SWE & Terminal Tasks):**
   - Rank rollouts strictly by `Verified Full Pass (1.0) > Partial Test Progress (0.1..0.9, e.g. public tests pass, hidden edge-case fails) > Zero-Edit Think-Spiral / Syntax Crash (0.0)`.
   - Emit two distinct preference pairs per hard multi-turn SWE task:
     - `(Full Pass vs Zero-Edit Cap-Hit Spiral)` -> cures `<think>` paralysis before first file inspection/edit.
     - `(Full Pass vs Partial-Test Premature Stop)` -> cures stopping without edge-case verification.
2. **`Turn-Boundary Skip-Observation` Credit (`TB-GAE` -> Per-Turn `<|DSML|>` Normalization in `loop_dpo_train.py`):**
   - Normalize multi-turn `<|DSML|>` log-probability margins per assistant action turn (rather than flat sum/mean over total tokens) while keeping `role="tool"` observations and `<think>` masked (`loss_mask = 0`), preventing long final patch turns from drowning out early Turn-1/Turn-2 research & tool-ordering decisions.
3. **Two-Round Unhinted On-Policy `Recursive Self-Rewrite (RSR)` Frontier Bootstrap (`api_msgs == saved_msgs`):**
   - Never inject hidden runbook hints into `api_msgs` that are stripped from `saved_msgs` (preserves 100% on-policy standing rule).
   - Instead, run 2 short recursive rounds (`Iter-1 -> 36-step update -> Iter-2`) on hard frontier tasks (`p_pass in 0.05..0.35`): `Iter-1` captures the initial `25k`-token breakthrough vs `65k` dead-end spiral; `Iter-2` re-samples 100% unhinted from the updated checkpoint to harvest the naturally condensed `~5k–8k`-token derivation.

---

## 3. Evidence-Backed `AC-8` Data & Architecture Queue

1. **Architecture / Speed Axis (`run_autoloop_ac8.py` + `overlay_fast_c81/`):**
   - `1-Pass Anchor-Only` (`VLLM_DS41_LOOP_ANCHOR_1PASS=1`, verified `0-ULP` SHA-256 identical to 2-Pass Anchor-Only, executing `40` layer-blocks/token instead of `52`) + shorter state-carry cores (`8L: L28–35`, `6L: L30–35`) + zero-Triton TileLang `candidate-81` rebase (`0/182` fixed-`BLOCK_M=16` batch invariance).
2. **Data Axis (100% On-Policy from `AC-7.1` across both idle rings via `14/16` instant-yield `HumanFirstSlotPool`):**
   - Patch `gen_wave2g_frontier_autoloop.py`: `max_tokens = 26624` + capture `finish_reason == "length"` dead-end spirals into `fails` (`spiral_cap_fail`) on $N \ge 10^5$ homomorphic-invariant & functional-graph tasks.
   - New clean-room open-ended 3D Spatial Handedness (`det`), `O(3)` Schoenflies Symmetry, Graph Automorphism Orbits, & Nonlinear Physical Equilibria generator (`numpy`/`networkx`/`sympy`/`scipy`, zero MCQs).
   - Fold existing `~180` verified SFT winners from `Waves 2C–2G` (+ 4 post-cutoff `Wave 2A` science winners) into Stage-1 SFT.
