# `AC-7.1` Launch Brief & Tweet Pack: Scaling Recurrent-Depth LoRA to `61.87M` Parameters + The `1-Pass Anchor-Only` Discovery

> [!IMPORTANT]
> **Pre-Release Hardware Speed Embargo Guardrail (For Blog Writer & Social Copy):**
> Per `spark-ds41f` benchmark discipline, **do not publish raw cluster decode rates or raw millisecond latency figures** prior to upstream release sign-off. Report **dimensionless relative speed multipliers** (e.g., `1.00×` zero-overhead rank doubling, `+14.3%` fast-overlay gain, `+23.5%` `1-Pass Anchor-Only` gain reaching `0.988×` of single-pass Stock speed), **speculative draft acceptance (`2.46` tokens/step)**, **model-level `Pass@1`**, **held-out `Golden-Val48` NLL**, and **`reasoning + content` token-count reductions (`-18%` to `-39%`)**.

---

## 1. Executive Headline (The 3-Sentence Story)

We scaled our clean-room MIT recurrent-depth adapter for **`DeepSeek-V4.1-Flash`** from **`AC-6` (`29.96M` params, `r=32 / entry=64`)** to **`AC-7.1` (`61.87M` params, `r=64 / entry=128`)** via `0-ULP` function-preserving **`Net2WiderLoRA`** expansion, `<think>`-masked preference alignment (`365` on-policy pairs), and post-`main_norm` chordal Block-32 FP8 speculative drafter alignment — incurring **`0.0%` runtime decode overhead (`0.999×` vs `r=32`)**. On held-out evaluation suites completed so far, **`AC-7.1` hits a perfect `24/24` (`100.0%`, `0` hallucinations) on `GroundedFaith-Hard24` (`Think`)**, **`16/16` (`100%`, `0` tool errors) on `DSH + Hermes` in `-39.4%` fewer tokens** (`1,202` vs `1,984` Stock), and **`16/19` (`84.2%` final / `94.7%` public, `99.48%` tool-call validity) on `Agentic19` in `-32.6%` fewer median tokens** (`6,879` vs `10,208` Stock). Even more surprisingly, ablating recurrent state carry across `r=64` checkpoints revealed that the Rank-128 `mHC` anchor entry mixer + Rank-64 Core/Coda adapters (`Anchor-Only`) beat full 2-pass carry on held-out NLL (`0.30330` vs `0.30352`) — enabling a **`1-Pass Anchor-Only` runtime flag (`VLLM_DS41_LOOP_ANCHOR_1PASS=1`) that skips Pass 0 with bit-exact `0-ULP` SHA-256 parity and runs `+23.5%` faster (`0.988×` of single-pass Stock speed) using the exact same adapter weights**.

---

## 2. Architecture & Training Progression (`Stock` → `AC-6` → `AC-7` → `AC-7.1`)

```mermaid
flowchart LR
    A["AC-6 (r=32, entry=64)<br/>29.96M params<br/>Val48 NLL: 0.30356"] -->|"Net2WiderLoRA<br/>0-ULP exact identity"| B["AC-7 Stage-1 SFT (Step 100)<br/>r=64, entry=128 (61.87M params)<br/>Val48 T=2 NLL: 0.30352<br/>Anchor-Only NLL: 0.30330"]
    B -->|"36-step think-masked DPO<br/>365 clean on-policy pairs"| C["AC-7.1 (Step 36 DPO)<br/>Val48 T=2 NLL: 0.30376<br/>Anchor-Only NLL: 0.30339"]
    C -->|"Chordal Block-32 FP8<br/>mtp.0.main_proj refit"| D["Production Export<br/>post-RMSNorm cos: 0.9898<br/>2.463 accepted tok/step"]
    D -->|"Default: T=2 Recurrent"| E["Full 2-Pass Mode<br/>0.808x Stock speed (+14.3% vs v1 overlay)"]
    D -->|"Opt-in: ANCHOR_1PASS=1"| F["1-Pass Anchor-Only Turbo<br/>0.988x Stock speed (+23.5% vs 2-Pass, 0-ULP)"]
```

### Five Technical Pillars for the Blog Post

1. **Why "Fast" Is Now Built Into the Runtime (`overlay_fast` + Zero-Cost Rank Doubling):**
   - Earlier `T=2` loop builds paid ~`29%` single-stream decode overhead from repeating Layers `24–35` and launching separate FP32 LoRA/cast kernels.
   - Our zero-rebuild **`candidate-78-fast` overlay** keeps native TileLang `wo_a` and MXFP8 SwiGLU fast paths active on our 5 adapted targets (`wq_a, wkv, wq_b, wo_b, shexp_w2`), fuses Block-32 `E4M3 + UE8M0` LoRA down-projections in registers, stacks `wq_a + wkv` into a single `wqakv` launch, and folds `mtp.0.main_proj` into load-time Block-32 FP8 (`KL = 0.000`, zero extra graph nodes).
   - **Result:** `+14.3%` single-stream speedup over the un-fused `AC-6` runtime — and when we **doubled** adapter capacity from `29.96M` (`r=32`) to `61.87M` (`r=64`) in `AC-7.1`, single-stream decode throughput stayed **`0.999×` (`100%` parity, zero rank-doubling penalty)** with **`2.463` accepted tokens per verification step**.

2. **`0-ULP` `Net2WiderLoRA` Warm-Start + Post-`main_norm` Chordal FP8 Drafter Alignment:**
   - Rather than training `61.87M` parameters from random noise, `expand_adapter_rank_warmstart.py` embeds `AC-6` (`r=32, entry=64`) into `(r=64, entry=128)` with orthogonal zero-initialized residual subspaces (`0.00000000` Step-0 functional drift), letting Stage-1 SFT immediately reach a new record **`0.303520` `T=2` NLL** (`0.303301` `Anchor-Only` NLL) by Step 100.
   - `refit_mtp_main_proj_chordal.py` solves the Block-32 FP8 `mtp.0.main_proj` alignment in **post-RMSNorm chordal space** (`0.9854 → 0.9898` cosine similarity against `T=2` hidden states), keeping speculative acceptance above Stock without modifying a single base-model weight (`L38–39` frozen).

3. **Gentle Epistemic Verification Without Losing DeepSeek's Personality (Waves `2C–2H`):**
   - We expanded our clean-room on-policy corpus (`861` SFT rows + `365` `<think>`-masked DPO pairs, `100%` MIT/Apache-2.0, `0` 13-gram overlap across all 7 eval suites, `drop_thinking = False` raw multi-turn `reasoning_content` preserved).
   - Crucially, we capped web-verification DPO pairs (`Wave 2H`) to just **`14 / 365` pairs (`3.84%`)** including explicit **zero-tool self-contained math calibration guards** — teaching the model to verify volatile external URLs/claims (`12/12 = 100%` URL verification, `0/30` armchair skips) while firing **`0` unnecessary web scrapes across `6/6` self-contained math problems** and eliminating `100%` of hallucinations on `GroundedFaith-Hard24` (`Think`: **`24/24 = 100.0%`**).

4. **The "Purple-Line" Discovery → `1-Pass Anchor-Only` Turbo Mode (`+23.5%` Speed, `0-ULP` Bit-Exact):**
   - Throughout `r=64` training, our live dashboard's `Anchor-Only` diagnostic curve (`entry.p1.gs = 0`, `a[:D] = 0`, `ω = 0.0`) consistently beat full 2-pass state carry on `Golden-Val48` NLL (`0.303301` vs `0.303520` on `AC-7`; `0.303392` vs `0.303761` on `AC-7.1`).
   - Why? When `anchor_only=True` and `ω=0.0`, Pass 1 (`p=1`) depends **only** on `anchor_h` (the output of Layer 23 entering the Rank-128 `mHC` entry mixer) and has **zero mathematical dependence on Pass 0 (`p=0`)**!
   - Wiring `VLLM_DS41_LOOP_ANCHOR_1PASS=1` into `candidate-78-fast` skips dead Pass 0 and allocates `0` extra `pass_swa_caches`, producing **bit-exact `0-ULP` SHA-256 identical outputs** to 2-Pass Anchor-Only (`6cd0d1b3... == 6cd0d1b3...`) at **`1.235×` (`+23.5%`) single-stream speed (`0.988×` of Stock `T=1` speed, `-21.0%` median first-token latency, `-19.0%` median per-token latency)** from the **exact same checkpoint files**.

5. **Independent External `4× DGX Spark` (`tp4-ring`) Community Validation (`PR #1357`):**
   - **Seth (`@sethforprivacy`)** independently qualified our MIT `v3` 5-target loop architecture on a 4-node `tp4-ring` (`candidate-78-r28`), confirming `100%` bitwise `TP=4` Gate B parity (`0/343` diffs), `20/20` tool gate at both `T=0` and `T=1`, `12/12` multi-turn agent loop (`0` duplicates), `73/75` (`97.3%`) `qeval`, `44–45/48` (`93.8%`) on `hard_eval` with `-22%` to `-41%` fewer tokens, higher speculative draft acceptance than Stock (`73.61%` vs `72.35%`), and `+16.7%` to `+25.7%` higher decode speed than 8-target adapters — and profiled + contributed a fixed-reduction `BLOCK_M=16` kernel restoring `0/182` strict batch invariance.
   - **Pieter (`@Fheodoor01`)** stress-tested multi-alias and long-context `tp4-ring` workloads (`#1372` and `PR #1357`), independently verifying that our `BF16` outlier RMS rescaling guard eliminates `route_partials` gate NaNs across pure and mixed `stock + loop` batches, and surfacing a non-CED `16,384`-token chunked-prefill workspace sizing edge case.
   - **`@LECYWZA`** kicked off the earliest independent review and `tp4-ring` KV-headroom check on `PR #1357`.

---

## 3. Master Release Scorecard (`Stock T=1` vs `AC-6` vs `AC-7` vs **`AC-7.1`**)

*(All evals run solo on a gateway-drained, display-masked 3-node `TP=3` ring; `<think>` strictly at native `effort = 75` / `"high"`, `Direct` at `enable_thinking = False`; token counts = `reasoning + content`.)*

| Evaluation Suite & Conditions | Stock `T=1` | `AC-6` (`r=32`, `29.96M`) | `AC-7` (`r=64` SFT, `61.87M`) | **`AC-7.1` (`r=64` + DPO, `61.87M`)** | Key Delta (`AC-7.1` vs `Stock` / `AC-6`) |
|---|---:|---:|---:|---:|---|
| **`GroundedFaith-Hard24` (`Think` / `Direct`)** *(`temp=0`)* | `23/24` / `21/24` | `23/24` / `21/24` | `23/24` / `21/24` (`331t`) | **`24/24 (100.0%)` / `21/24 (87.5%)`** | **First `100.0%` (`0` hallucinations) on `Hard-24` Think** |
| **`GroundedFaith-40` (`Think` / `Direct`)** *(`temp=0`)* | `39/40` / `37/40` | `39/40` / `38/40` | — | **`39/40 (97.5%)` / `38/40 (95.0%)`** | **`63/64 (98.4%)` Think / `59/64 (92.2%)` Direct** across `GF-64` |
| **`DSH + Hermes` 16-Task Multi-Turn** *(`temp=0, e=75`)* | `16/16 (100%)` *(1,984t)* | `16/16 (100%)` *(1,320t, 1 err)* | — | **`16/16 (100.0%)` *(1,202.2t, 0 err)*** | **New record `-39.4%` tokens vs Stock (`-8.9%` vs `AC-6`), `0` tool errors, `-30.3%` wall time** |
| **`Agentic19` Native `<\|DSML\|>`** *(`temp=0, e=75`, `final` / `public`)* | `16/19 (84.2%)` / `18/19` *(10,208t med, 3 err)* | `15/19 (78.9%)` / `17/19` *(10,179t med, 2 err)* | — | **`16/19 (84.2%)` / `18/19 (94.7%)`** *(6,879t med, 1 err)* | **`+5.3 pp` over `AC-6`, `99.48%` tool validity (`190/191`), `-32.6%` median tokens, `-30.7%` batch wall** |
| **`Firecrawl-Epistemic-10` (`10×3=30`)** *(`temp=0.6, e=75`)* | — | — | `28/30 (93.3%)` *(0 skips)* | **`23/30 (76.7%)` · `12/12 (100%)` URL** | **`0/30` armchair skips + `0/6` unnecessary math scrapes** |
| **`/v1/messages` AntiRep-6 (`32k–64k`)** | `6/6 (100%)` | `6/6 (100%)` | `6/6 (100%)` *(76.2s)* | **`6/6 (100.0%, rep8=0.0)`** *(68.1s)* | **`100%` clean `end_turn` up to `61.8k` prompt / `64k` budget (`-10.6%` faster than `AC-7`)** |
| **`LiveCodeBench v6` (`hard20` / `lcb53 @ 64k`)** *(`temp=0, e=75`, regraded / strict)* | `14/20` / `42/53 (79.2%)` *(8 caps)* | `17/20` / `47/53` (`45/53` strict, *3 caps*) | `17/20 (85.0%)` *(0 caps, 15,510t)* | **`18/20 (90.0%)` / `47/53 (88.7%)` strict & regraded *(1 cap)*** | **Record `18/20` `hard20`, `14/14 (100%)` LeetCode, `8/8` Med, `+2` strict over `AC-6`, caps `8 → 3 → 1`** |
| **`GPQA Diamond` (`198` items)** *(`temp=1, top_p=1, max=64k, e=75`)* | `92.17%` *(4-ep, 7,045t)* | `91.79% ± 1.74%` *(4-ep, 5,769t, 2,013t med)* | `176/198 (88.89%)` *(1-ep, 2,164t med)* | **`182/198 (91.92% ± 1.94%)` *(1-ep, 1,753.5t med, 1 cap)*** | **`83/86 (96.5%)` Physics (`1,511t`), `-16.3%` mean tok vs Stock, `-12.9%` med & `-24.2%` `p90` vs `AC-6`** |
| **M3 Ultra `Golden-Val48` NLL (`T=2` / `Anchor-Only`)** | `0.311941` | `0.303561` | **`0.303520` / `0.303301`** | **`0.303761` / `0.303392`** | **`-0.00818` (`T=2`) to `-0.00855` (`Anchor-Only`) nats vs Stock** |
| **Official `spark bench` (`single-stream` `7c59b27e8503`, `c=1`)** | `1.000×` ref | `0.809×` (`AC-6 Fast`, `+14.3%` over `0.708×` v1) | `0.800×` (`2-Pass`) · **`0.988×` (`1-Pass Anchor`)** | **`0.808×` (`2-Pass`, `2.463` tok/step)** | **`0.999×` parity vs `r=32` (`0%` rank-doubling cost); `+23.5%` in `1-Pass Anchor-Only` mode** |

> [!NOTE]
> **What Was & Wasn't Measured Yet (Transparency Clause for Technical Readers):**
> Official single-stream speed ratios above come from `bin/spark bench --suite single-stream` (`7c59b27e8503`, `c=1`, `60s` warmup + `300s` measured over 10 windows, `thinking=False`, `0` foreign requests on a drained `TP=3` ring). Multi-stream sampled `A-B-A` (`c=16/8/1`, `temp=1`) was previously completed for `AC-6 Fast` and is scheduled alongside our upcoming `candidate-81` TileLang rebase for `AC-7.1` and `1-Pass Anchor-Only`.

---

## 4. Ready-to-Post X / Tweet Thread Draft (Embargo-Safe, Punchy, Zero Raw Rates)

**Tweet 1 (Unveil Hook):**
> Unveiling **`AC-7.1`** (`adapter-candidate-7.1`, MIT) for **DeepSeek-V4.1-Flash** (`spark-ds41f` PR #1357):
>
> We doubled recurrent adapter capacity (`30M → 61.9M` params, `r=64 / entry=128`) via `0-ULP` Net2WiderLoRA + `<think>`-masked DPO + chordal FP8 drafter alignment — with **0.0% runtime slowdown** over `r=32`:
> • **24/24 (100%)** `GroundedFaith-Hard24` (`0` hallucinations!)
> • **182/198 (91.92%)** `GPQA Diamond` (`96.5%` Physics, `-12.9%` med tok vs `AC-6`)
> • **47/53 (88.7%)** strict `LiveCodeBench v6 @ 64k` (`14/14` LeetCode, **18/20** `hard20`, `8 → 1` cap hit)
> • **16/16 (100%)** `DSH+Hermes` in **-39.4% fewer tokens** & **99.48%** `<|DSML|>` tool validity on `Agentic19` 🧵👇

**Tweet 2 (The Purple-Line / `1-Pass Anchor-Only` Surprise):**
> Biggest architectural surprise from scaling to `r=64`:
>
> Across every `r=64` checkpoint, our `Anchor-Only` diagnostic (`gs=0`, `a[:D]=0`) beat full 2-pass state carry on held-out NLL (`0.30330` vs `0.30352`).
>
> Because Pass 1 has *zero* mathematical dependence on Pass 0 in that regime, `VLLM_DS41_LOOP_ANCHOR_1PASS=1` skips Pass 0 entirely — delivering **0-ULP bit-exact SHA-256 parity** at **+23.5% higher single-stream speed (~99% of single-pass Stock speed)** using the **exact same adapter weights**!

**Tweet 3 (Open-Source Clean-Room Links & Personal Community Thanks):**
> 100% clean-room MIT weights, zero base-weight surgery (`L38–39` frozen), zero-rebuild `candidate-78-fast` overlay, and full training/data receipts:
>
> 🤗 Weights & Overlay: `huggingface.co/JordiHugging/spark-ds41f-loop-adapter`
> 💻 Trainer (`MLX` Boundary-20 stem cache): `github.com/JordiPosthumus/dsv41-loop-train`
> 📊 Clean-Room Data & Receipts: `github.com/JordiPosthumus/spark-ds41f-loop-data`
>
> Huge personal thanks to **Seth (`@sethforprivacy`)**, **Pieter (`@Fheodoor01`)**, and **`@LECYWZA`** for their rigorous independent `tp4-ring` testing & profiling on `spark-ds41f#1357` — and to **Christopher Owen (`@christopherowen`)** & **Jason Titus (`@jasontitus`)** for the foundation this builds on!

---

## 5. Personal Acknowledgements & Community Testing Credits (Include in Blog Post!)

Please include a warm, dedicated **Acknowledgements** section in the blog post thanking each contributor personally by name/handle and highlighting what they tested or built:

- **Seth (`@sethforprivacy`):** Ran an exhaustive independent 4-node DGX Spark `tp4-ring` (`200GbE`) qualification across three checkpoints (`v3-untied-t2-dpo-final`, `v3-concise-agentic-final`, and `R5-A@300`) plus `LoopCD-Hidden` — verifying `100%` bitwise `TP=4` Gate B parity, `20/20` tool gates (`T=0` & `T=1`), `12/12` multi-turn agent loops, `73/75` `qeval`, `44–45/48` `hard_eval`, and higher speculative draft acceptance than Stock. Even better, Seth captured matched Rank-0 `torch.profiler` traces isolating `cuBLAS`'s batch-size-dependent `gemmSN_NN_kernel → cutlass::Kernel2` switch and contributed a fixed-reduction `BLOCK_M=16` kernel that restores `0/182` strict batch invariance.
- **Pieter (`@Fheodoor01`):** Put PR `#1357` through real-world multi-alias (`stock` + `loop`) and long-context chunked-prefill testing on a 4-node `tp4-ring` (`#1372` and `#1357`), isolating and re-qualifying our `BF16` outlier RMS rescaling fix across pure and mixed `stock + loop` batches (`0` `route_partials` gate NaNs), and catching a non-CED `16,384`-token prefill workspace-lock edge case so `TP=4` deployments stay rock-solid.
- **`@LECYWZA`:** Stepped up right at launch on PR `#1357` with the earliest independent code review, `tp4-ring` 1M-context KV budget audit, and external verification offer.
- **Christopher Owen (`@christopherowen`):** Creator of `spark-ds41f`, whose SM100 TileLang kernels, CED bounded replay, DSpark speculative decoding, and fail-closed `A-B-A` benchmark methodology set the engineering bar for everything in this project.
- **Jason Titus (`@jasontitus`):** Pioneer of the DeepSeek-V4.1 recurrent-depth loop architecture, per-stream `WorkspaceEntry` formulation, `sushi-dsv41-loop-v1` adapter layout, and MIT `mlx-stq-trainer` (building on `beamivalice/sushi#280` and `LoopCD-Hidden`, `arXiv:2610.02185`).

---

## 6. Public Repository Update Checklist (Staging Ready for Push Approval at `~11:55 AM`)

- `JordiHugging/spark-ds41f-loop-adapter`:
  - `checkpoints/adapter-candidate-7.1/` (`entry.safetensors`, `core/`, `coda/`, `mtp_main_proj_folded_fp8_t2.safetensors`, `loop.json`, `ac7_1_selection_receipt.json`) + `checkpoints/adapter-candidate-7/` (optional SFT reference) + updated `overlays/candidate-78-fast/` (`VLLM_DS41_LOOP_ANCHOR_1PASS=1` wired) + updated `SHA256SUMS` & model card.
- `JordiPosthumus/dsv41-loop-train`:
  - Synced `overlays/candidate-78-fast/{loop.py,model.py}` (`anchor_1pass` already staged locally), updated `README.md` flagship table with `AC-7.1`, and `docs/AUTOLOOP_AC8_ANTI_BENCHMAX_AND_RSI_PLAN.md`.
- `JordiPosthumus/spark-ds41f-loop-data`:
  - `receipts/ac7_1_release_scorecard.json` + updated `README.md` (`Pass@1`, `Golden-Val48` NLL, and token-length deltas only; `0` raw speed/path leaks).
