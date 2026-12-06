# DeepSeek-V4.1-Flash Loop Training — Agent Guide & Standing Rules

Welcome! If you have been pointed at this repository to audit or improve data curation, training loss mechanics, hyperparameters, or inference profiles, start with:
1. **[README.md](./README.md)** — Full architecture contract, script map, canonical `Phase-2A → Phase-2B → Stage-2 DPO` commands, and highest-leverage next experiments.
2. **[STANDING_RULES.md](./STANDING_RULES.md)** — Full mandatory constraints.
3. **[docs/CONCISE_LOOP_LEARNINGS_2026-12-06.md](./docs/CONCISE_LOOP_LEARNINGS_2026-12-06.md)** — Root-cause forensics on `<think>` verbosity, `LoopSFT` / `LoopDPO` gradient mechanics, TP=3 wall-clock breakeven laws, and the 13-cell Ring 2 grid search.

---

## Non-Negotiable Standing Rules (NEVER VIOLATE)

1. **Effort & Mode Fidelity (`effort = 75` ONLY for `<think>`):**
   - All thinking traces MUST be generated and tokenized at native High (`effort = 75`, `reasoning_effort = "high"`). Never use `effort = 50` (`"low"`) or `"medium"` (invalid in DS-V4.1 `encoding.py`).
   - Direct (non-thinking) traces MUST use `enable_thinking = False` (`effort = None`, zero `<think>` tags).
2. **100% On-Policy Multi-Turn Fidelity (`drop_thinking = False`):**
   - Keep `api_msgs == saved_msgs` verbatim with raw un-stripped `reasoning_content` across tool turns. Never synthetically rewrite or truncate inside `<think>...</think>` — filter whole verified on-policy trajectories (`L_(1)` Wilks selection) instead.
3. **ZERO Private Data & 5-Suite 13-Gram Decontamination:**
   - Never read `~/.dsh/sessions`, `~/.hermes`, private repos, accounts, or local config files containing hostnames/IPs/usernames.
   - Every dataset build MUST pass `v3_generators/loop_decontam.py` with **`0` 13-gram overlaps** against `lcb53`/`lcb60`, `HumanEval+`, `MBPP+`, `Agentic19`, and `dsh_hermes_eval16`, and preserve bit-identical `loopdata_v3_golden_val48.jsonl` (`sha256: 6a6ed6343b91283dbfb47f94ed54a37c53a53bfa07f270ceb105fad90337b392`).
4. **Zero-Fork `spark-ds41f` PR #1357 Compatibility:**
   - Format `sushi-dsv41-loop-v1`, core `L24–35`, coda `L36–37` (`--coda-lora-layers 2`), `L38–39` frozen, 5 targets (`wq_a, wkv, wq_b, wo_b, w2`), `--scale 2.0`, `delta_rms_match = false`, zero base-weight surgery.
5. **Conciseness & Loss Guardrails (Do Not Regress):**
   - Keep `--surprisal-alpha 0.0` (positive surprisal weighting shrinks `ce_w[</think>]` to `~0.81x` while boosting `"Wait..."` pivots up to `2.875x`).
   - Keep `--kl-stride 0 --kl-window 128` in both `loop_sft_train.py` and `loop_dpo_train.py` so forward KL anchors final answers/code/tool-calls without clamping `<think>` termination to 1-pass Stock `T=1`.
   - Keep `ret` (`ce_w = 0`, KL-only retention) **100% `Direct` non-thinking rows** (`0` `<think>` rows in `ret`).
   - In DPO pair construction (`scripts/build_concise_sft_and_dpo_v3.py`), enforce **monotonic non-bloat**: never pair a verbose winner `y+` against a shorter failure `y-` (`len(y-) >= 1.15 * len(y+)` for fail negatives, else `>= 1.75x` long-pass negative with verified answer tokens masked out of negative loss).
6. **StarGate & M3 Ultra Guardrails:**
   - Never drain both StarGate rings simultaneously; preserve `>= 2` free slots (`<= 14/16`) on any active StarGate ring, and cap `EXL3_STEM_CACHE_GB` / `EXL3_TRAIN_CACHE_GB` at `64–80` GB on 512 GiB M3 Ultra.
