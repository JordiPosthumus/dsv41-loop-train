# `v3_generators` — 100% MIT Procedural Trace & Verifier Suite

All code and generated prompts/rows in this directory are **100% original procedural Python (MIT License)** — zero ShareAlike, zero NonCommercial, zero closed-model judges, and zero benchmark leakage.

Built for DeepSeek V4.1 looped-adapter training (`mlx-stq-trainer`, crediting `@jasontitus` / Jason Titus) to strengthen:
1. **Latent State Composition (`hc_mult=4` / `loop_state_gain`)** via pure-CPU zero-CoT **Silent Multi-Hop** (`gen_silent_multihop.py`).
2. **Quantitative Finance & Trading** (`gen_finance_trading.py`): Limit Order Book matching & microstructure, compound backtest bug audits (lookahead/gap-stop/Sharpe/fees), and CRR Binomial/Black-Scholes/Greeks/IV verification.
3. **Game Development & Long-Context Sparse-Indexer Retrieval** (`gen_gamedev.py`): Fixed-timestep ECS/input-buffer/coyote-time audits, 3D Ray-AABB + weighted corner-safe A*, `O(N^2) -> Spatial Hash (>=5x speedup)` broadphase optimization, and 9-file `~10K`-token multi-file game mini-repo audits targeting `L24/28/32` sparse indexers.

## Quick Start (Tomorrow Morning)

### 1. Verify all generators & emit prompt packs
```bash
python3 generate_v3_prompts.py --test --generate
```

### 2. Generate verified traces with `v2_super_coda2@600` (Loop=2/3) + 30% Stock Anchor Mix
```bash
python3 run_v3_trace_factory.py \
  --prompts out/v3_all_code_prompts.jsonl \
  --out ../v3_traces/v3_verified_code_traces.jsonl \
  --url http://127.0.0.1:18092/v1 \
  --stock-url http://127.0.0.1:18091/v1 \
  --stock-frac 0.30 \
  --effort 75 \
  --k-stages 2,6,12 \
  --concurrency 4
```

`out/rows_silent_multihop.jsonl` (240 zero-CoT direct rows) is **already ready to train** immediately with zero GPU inference!
