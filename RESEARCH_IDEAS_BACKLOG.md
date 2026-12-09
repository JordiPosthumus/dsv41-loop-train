# DeepSeek-V4.1-Flash Loop Adapter (`sushi-dsv41-loop-v1`) — Research Ideas Backlog

## 1. Weight-Space Learning & Exact Dense-Delta ($\Delta W$) Subspace Surgery
*Added 2026-12-08 — inspired by [`weightspacelabs/theta-3B`](https://huggingface.co/weightspacelabs/theta-3B) ("Weight Space Learning"), adapted losslessly to our custom recurrent `T=2` MLA + 256-expert routed MoE + untied cursor loop adapter (`L24–37`, `entry_proj` `r=128`, loop gates `gs/gm`):*

- **Why exact local $\Delta W$ SVD instead of passing weights through `theta-3B`'s VAE directly:**
  `theta-3B`'s 3B LAPE VAE is lossy and completely OOD on `DeepSeek-V4.1-Flash` MLA/MoE + untied `t=0/t=1` loop cursors. Instead, we operate directly on the exact dense deltas $\Delta W_\ell^{(t)} = s \cdot B_\ell^{(t)} A_\ell^{(t)}$ on M3 Ultra (512 GiB unified memory, ~10s per full adapter pass, zero VAE reconstruction noise).
- **1A. KnOTS / Joint-SVD Orthogonal Task-Vector Merge (`AC-8` $\oplus_\perp$ `jason`):**
  - On `tool-eval-bench v3.0.1`, `AC-7.1` (`196/208`) cured `TC-51, 50, 67` while `jason` (`195/208`) passed `TC-98` (multi-hop transitive prompt injection).
  - Compute the joint SVD across $[\Delta W_{\text{AC-8}}, \Delta W_{\text{jason}}]$ per `(layer, pass_cursor, target)`, project out conflicting singular directions (KnOTS / SVD-TIES), and re-factor back into a single zero-overhead **Rank-64** `sushi-dsv41-loop-v1` adapter + refit chordal `DSpark` MTP.
- **1B. Gavish–Donoho Optimal Singular-Value Shrinkage (Weight-Space Denoising):**
  - Apply Marchenko–Pastur / Gavish–Donoho soft/hard singular-value shrinkage to the noisy tail singular values (e.g. ranks `48..64`) of each $\Delta W_\ell^{(t)} = U \Sigma V^\top$ post-DPO to strip SFT/DPO batch noise while preserving >99% of functional signal and improving `DSpark` draft acceptance.
- **1C. `WiSE-FT` / SLERP Trajectory Interpolation & Extrapolation (`AC-7.1` $\leftrightarrow$ `AC-8`):**
  - Sweep $\alpha \in \{0.75, 1.0, 1.15\}$ on $\Delta W(\alpha) = (1-\alpha)\Delta W_{7.1} + \alpha\Delta W_{8.0}$ (re-compressed to exact Rank-64 via SVD + gate interpolation) at zero training cost.

## 2. Two-Gear Elastic Serving (`neko-legends/spark-bench` Alignment)
- **Gear 1 (`40L` 1-Pass Anchor-Only, `VLLM_DS41_LOOP_ANCHOR_ONLY=1 VLLM_DS41_LOOP_ANCHOR_1PASS=1`):** Near-Stock `T=1` decode throughput (`~84–86 tok/s` single, `~255 tok/s` 8x) while keeping `L24–37` pass-0 SFT/DPO protocol & brevity improvements.
- **Gear 2 (`52L` Full State-Carry `T=2` — or `48L` `8L` / `46L` `6L` "Gear 1.5"):** Full recurrent state-carry reasoning lift on hard math, multi-file debugging, and 3D spatial/CAD synthesis.
- **Next step after `AC-8` A/B results:** Per-request StarGate gateway routing (`Gear 1` default interactive/chat, `Gear 2` for `reasoning_effort="high"` hard coding/math/CAD).

## 3. Code-CAD / Watertight 3D Printing (`build123d` + OpenCASCADE Execution Loop)
- Pair `Wave 2I` 3D $O(3)/SO(3)$ spatial-symmetry invariants with an executable `build123d` / OpenCASCADE B-rep & mesh preflight verifier (watertight manifold check, zero self-intersections, bounding-box/hole-tolerance check, overhang/wall-thickness gate) for `AC-9` Wilks (`m >= 6`) synthesis.
