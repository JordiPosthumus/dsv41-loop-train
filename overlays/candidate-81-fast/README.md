# `candidate-81-fast` Pure-TileLang Overlay for `spark-ds41f:candidate-81` & `candidate-82` Gear-1 Profiles

Drop-in 7-module pure-TileLang runtime overlay (`overlays/candidate-81-fast/`) for `spark-ds41f:candidate-81` (including the exact FP8 `E4M3` zero/subnormal decode fix on `wo_b` / `shexp_w2` and opt-in **Gear 1 (`1-Pass 40L` No-Loop)** `VLLM_DS41_LOOP_ANCHOR_1PASS=1` execution), plus a ready-to-use `candidate-82` native `loop` endpoint profile (`example-profile-c82-ac8-6l-gear1.json`).

## Recommended Configuration: `adapter-candidate-8-6l_l30_35` in **Gear 1 (No-Loop `1-Pass 40L`)**

- **`Golden-Val48` Held-Out NLL:** **`0.302996`** in Gear 1 (`1-Pass 40L`, `ANCHOR_ONLY=1` + `ANCHOR_1PASS=1`) vs. `0.305053` in Gear 2 (`2-Pass 46L`) and `0.311941` on Stock `T=1`.
- **How Gear 1 Works (`0` Extra Layer Re-Entries):** Setting `VLLM_DS41_LOOP_DEPTH=2`, `VLLM_DS41_LOOP_ANCHOR_ONLY=1`, `VLLM_DS41_LOOP_ANCHOR_1PASS=1`, and `VLLM_DS41_LOOP_CD_OMEGA=0.0` (or `"depth": 2, "anchor_only": true, "anchor_1pass": true, "cd_omega": 0.0` on `candidate-82`) skips Pass 0 completely so the model executes **40 layer-blocks per token (zero loop)** while retaining both the `r=64` LoRA (`L30-37`) and the `1-Pass` entry residual projection (`0-ULP` bit-exact parity to 2-Pass Anchor-Only).
- For pure `Gates=0` LoRA (`0.303305` NLL, zero entry projection), set `VLLM_DS41_LOOP_DEPTH=1` (`"depth": 1`).
