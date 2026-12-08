# `candidate-78-fast` Drop-In Overlay for `spark-ds41f:candidate-78` (Zero Image Rebuild)

This directory contains the 8 drop-in Python modules (`overlays/candidate-78-fast/`) that run **`checkpoints/adapter-candidate-7.1`** (`r=64, entry=128`, `T = 2, omega = 0.0`), `checkpoints/adapter-candidate-7`, or `checkpoints/adapter-candidate-6` on an existing `spark-ds41f:candidate-78` container via read-only file bind mounts — **no Docker image rebuild required**.

## What `candidate-78-fast` Adds Over Baseline 8-Target Loop Overlays

1. **5-Target Native TileLang Fast Paths (`wo.py`, `moe.py`, `model.py`):** Keeps `spark-ds41f:candidate-78`'s fused TileLang `wo_a` projection, fused `act_fn.forward_mxfp8(gate_up)` SwiGLU, and Pass-1 `mhc(write_bf16=False)` active whenever an adapter leaves `wo_a`, `w1`, and `w3` unadapted (`wq_a, wkv, wq_b, wo_b, shexp_w2`).
2. **Fused Triton Tensor-Core MXFP8 LoRA + Stacked `wqakv` (`loop.py`, `attention.py`):** Decodes Block-32 `E4M3 + UE8M0` in registers directly into Tensor-Core `tl.dot` (`0` `[M, K]` FP32 dequantize buffers in HBM), stacks `wq_a + wkv` LoRA into one `wqakv` launch, folds `lora_scale` into BF16 `(A, B)` at load, and writes in-place via `addmm_`.
3. **Load-Time Folded Block-32 FP8 `DSpark` `mtp.0.main_proj` Alignment (`dspark.py`, `loop.py`):** Automatically applies `mtp_main_proj_folded_fp8_t2.safetensors` inside `DSparkDeepseekV4ForCausalLM.process_weights_after_loading` with zero runtime overhead.
4. **Overflow-Safe `BF16` Outlier Guard (`loop.py`):** `amax`-scaled RMS above `1e16` up to `BF16_MAX (3.3895e38)` in `entry_apply` and `loop_cd` (`0`-ULP bitwise identical on all normal/Sink tokens) while keeping stock `mhc.py` and `SinkSampler` untouched.
5. **Loop Boundary & Speculative Pruning (`model.py`, `adaptive_verification.py`):** Dynamic `L35 (Pass 1) -> L24` `NEXT` L2 prefetch, final-pass `L35 -> L36` `mhc.post_pre` fusion, pure-decode multi-request `DeadRows` pruning, and optional `VLLM_DS41_LOOP_REUSE_TOPK=1` (set `"0"` to re-run the sparse indexer on Pass 2 beyond 512 tokens).
6. **Optional `1-Pass Anchor-Only` Execution Mode (`loop.py`, `model.py`):** Using the **exact same `adapter-candidate-7.1` / `adapter-candidate-7` checkpoint**, setting `"VLLM_DS41_LOOP_ANCHOR_ONLY": "1"` and `"VLLM_DS41_LOOP_ANCHOR_1PASS": "1"` (with `"VLLM_DS41_LOOP_CD_OMEGA": "0.0"` and `"VLLM_DS41_LOOP_DEPTH": "2"`) skips dead Pass 0 entirely (`1` pass through `L24..35` instead of `2`, `0` extra `pass_swa_caches`) with bit-exact `0-ULP` SHA-256 output parity to 2-Pass Anchor-Only.

## Quickstart (`TP=1` or Multi-Node `TP=2/3/4`)

> **Important (`TP=3` and `TP=4` Long-Context Prefill):** Always keep `"VLLM_DS41_CED_REPLAY_WINDOW": "2560"` enabled in your cluster profile `environment` block (as in `example-profile-c78-ac6-fast.json`). Bounded CED replay compacts `L20..39` prefill chunks cleanly within the locked vLLM MoE workspace up to full `1M` context.

1. Download both `checkpoints/adapter-candidate-7.1` and `overlays/candidate-78-fast` into your `spark-ds41f` checkout's `cache/`:
   ```bash
   pip install -U "huggingface_hub[cli]"
   hf download JordiHugging/spark-ds41f-loop-adapter \
     --include "checkpoints/adapter-candidate-7.1/*" "overlays/candidate-78-fast/*" \
     --local-dir ./cache/hf-loop-fast

   mkdir -p ./cache/loop-overlay-fast ./cache/loop-overlay
   cp -a ./cache/hf-loop-fast/overlays/candidate-78-fast/*.py ./cache/loop-overlay-fast/
   cp -a ./cache/hf-loop-fast/checkpoints/adapter-candidate-7.1 ./cache/loop-overlay/
   ```
2. **Important on Multi-Node (`TP > 1`):** `rsync` `./cache/loop-overlay-fast/`, `./cache/loop-overlay/adapter-candidate-7.1/`, and your `config/*.local.json` profile to **every** worker node before starting (if a bind-mounted `.py` file is missing on a peer node, Docker auto-creates an empty directory!).
3. Merge the `mounts` and `environment` blocks from `example-profile-c78-ac6-fast.json` into your local `candidate-78` cluster config (setting `"VLLM_DS41_LOOP_DIR": "/cache/loop-overlay/adapter-candidate-7.1"` and keeping your own `shape`, `nodes_config`, and `distributed.master_addr`), then start with:
   ```bash
   ./bin/spark --cluster-config config/<your-fast-profile>.local.json cluster start --replace --change-shape --apply
   ```
4. Verify in `docker logs spark-ds41f`:
   - `spark_ds41 loop-fast bound`
   - `DSpark main_proj folded Block-32 FP8 override applied`
