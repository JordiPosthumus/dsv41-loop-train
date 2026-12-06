# DS-V4.1-Flash Loop & Serving Experiment Backlog

> **Evaluation Discipline Rule:** Every item below is parked strictly for standalone, controlled ablations **after** `adapter-candidate-6` (`AC-6`) completes its standard uniform-temperature apples-to-apples evaluation against Stock `T=1`. Never mix sampling/engine changes into adapter-candidate scorecards.

---

## 1. Phase-Aware Sampling Ablation (`<think>` Warm -> Answer / `<|DSML|>` Cool)
- **Inspiration:** `@raspy135` / SmallTide Qwen4-35B-A3B result (`temp = 0.9` inside `<think>` -> `temp = 0.6` after `</think>`, `"Zero thinking loops"`, `+0.98 pp` GPQA Diamond, `+3.33 pp` AIME 2024) + our 2026-12-06 Ring 1 `/v1/messages` repetition-loop postmortem (`docs/INCIDENT_2026_12_06_RING1_REPETITION_MEMGUARD.md`).
- **Hypotheses on `DeepSeek-V4.1-Flash` (`candidate-78`):**
  1. **Eliminates Cold-Temp `<think>` Limit Cycles on `/v1/messages`:** Coding harnesses calling `POST /v1/messages` with `temperature = 0.0` (or low temp for deterministic edits) currently force `<think>` into greedy argmax, where any moderately favored cycle ($p > 0.5$) locks forever (`15/15` greedy `DSpark` draft acceptance). Enforcing `T_think ≈ 0.85–0.95` breaks limit-cycle attractors inside `<think>`.
  2. **Reduces Post-`</think>` Code & `<|DSML|>` Tool-Call Slips:** Cooling from `1.0` -> `0.50–0.60` immediately after `</think>` (and inside `<|DSML|>function_calls` arguments) reduces low-probability indentation/character slips in `edit_file` `old`/`new` substrings and competitive-coding syntax without sacrificing `<think>` exploration.
  3. **Boosts Lossless `DSpark` Greedy-Draft Acceptance During Answer Streaming:** Under `draft_sample_method = "greedy"` + `rejection_sample_method = "block"`, per-position acceptance scales directly with $p_{\text{target}}(\hat{x}_{\text{draft}}; \tau)$. Cooling $\tau: 1.0 \to 0.55$ post-`</think>` sharpens $p_{\text{target}}$ on the mode during visible code/prose streaming while keeping `<think>` exploratory.
- **Clean Implementation Sketch (Standalone Engine LogitsProcessor / Sampler Hook, 0 Weight Changes):**
  - Track per-request state bit `in_thinking_phase` initialized from prompt suffix (`<think>` open vs closed) and flipped on `</think>` token ID (`eos_think_id`).
  - Apply `tau = tau_think` while `in_thinking_phase == True`, switching to `tau = tau_answer` once `</think>` is committed to output token IDs.
- **Controlled Ablation Matrix (Post-`AC-6`, Strictly Separate from Adapter Benchmarks):**
  - Arms (all on identical fixed model weights, rotating paired order):
    1. Uniform `temp = 1.0` (DeepSeek / `candidate-78` stock reference)
    2. Uniform `temp = 0.6`
    3. Phase-aware `(T_think = 0.90, T_answer = 0.55)`
    4. Cold-harness stress `(client requests temp = 0.0)` with vs without `T_think >= 0.85` floor on `/v1/messages`
  - Metrics: `GPQA Diamond` (`198 × 4`), `lcb53 @ 64k`, `Agentic19` (`edit_file` error rate), `/v1/messages` long-context repetition rate, and `DSpark` mean accepted tokens/step split by `<think>` vs post-`</think>`.

---

## 2. Optional `VLLM_DS41_LOOP_TAPER_TOKENS` Long-Context Gate Taper (`> 65,536` Tokens)
- **Context:** Loop adapters (`AC-5`, `AC-6`) train on sequences `<= 8k–16k` and are benchmark-qualified up to `65,536` tokens. Smoothly tapering `p1` gate scale toward `0` beyond `65,536`–`131,072` context tokens protects `100k–1M` multi-turn sessions from out-of-distribution recurrent logit sharpening while keeping `<= 64k` behavior bit-identical.

---

## 3. Optional Stage-2 Untied Pass-3 Corrector (`entry.1` / `p2` Only, Freezing `AC-6`)
- **Context:** Only if offline `T = 3` (`64` layer passes) is ever desired: keep `AC-6` (`LoRA + p1`) 100% frozen so `T = 2` serving is uncompromised, and train only a `4.2M`-param `entry.1` (`p2`) residual corrector on hard `lcb53` / `GPQA` misses.
