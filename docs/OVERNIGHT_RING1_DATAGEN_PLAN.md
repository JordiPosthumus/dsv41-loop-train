# Overnight Ring 1 (`ds41f-ring`) High-Throughput On-Policy Data-Gen Plan

## 1. Standing Operational Agreement with Jordi (Hard Rule)
- **DO NOT ramp up Ring 1 data-gen seats automatically or on a clock timer.**
- Keep Ring 1 polite (`2` seats, `<= 14/16` total active slots) **until Jordi explicitly gives the word** confirming all heavy interactive StarGate work is finished for the night.
- Meanwhile, whenever **Ring 2 (`ds41f-ring2`, `:18092`)** is drained (`drained: true`) for `AC-6` capability gates, `bin/spark bench --suite sampled` A-B-A, or overnight paired `GPQA Diamond` + `Hourglass`, **pin data-gen strictly off Ring 2 (`0` seats on `:18092`)** so Ring 2 has zero contention.
- **Once Jordi gives the green-light word** (and Ring 1 is serving `AC-6` with `2.50 GiB` KV headroom):
  - Ramp Ring 1 (`:18091`) to **`12` concurrent seats**, keeping the dynamic StarGate yield clamp (`allowed = min(12, max(0, 14 - external_reqs))`) active so `>= 2–4` slots remain instantly free if any overnight StarGate request arrives.

---

## 2. Two-Phase Overnight Data-Gen Curriculum (Targeting `AC-7`)

### Wave 2A (~2.5–3h at 12 seats on Ring 1): Complete Current 48-Task Deep-Wilks Queue on `AC-6`
- Finish the remaining `35 / 48` tasks (`13 / 48` already completed on `AC-5` with `0` skipped) across:
  - **Bucket 1:** Exact algorithmic DP, trees, bitmasks, games (`m = 16`, $L_{(1)}$ winner + clean-stop DPO pair).
  - **Bucket 2:** Multi-turn `<|DSML|>` repository bugfix & feature tasks (`drop_thinking = False`, `effort = 75`, `pytest` oracle).
  - **Bucket 3:** Graduate physics, quantum mechanics, PDE/ODE, and numerical linear algebra (`rtol = 1e-8` oracle).

### Wave 2B (~5h overnight at 12 seats on Ring 1): Targeted OOD Gap-Filler Queue for `AC-7`
Designed specifically around the three remaining real-world OOD boundaries of a `31M` recurrent looper (`L24–37`, frozen MoE experts):
1. **Long-Context (`16k–28k` Token) Repetitive CI/Log + Multi-File `<|DSML|>` Triage (`40%`):**
   - Directly immunizes `T=2` Pass-2 state carry (`p1`) against long-context repetitive tool/compiler logs (the exact OOD regime identified in `docs/INCIDENT_2026_12_06_RING1_REPETITION_MEMGUARD.md`) while fitting inside M3 Ultra's `28,672`-token boundary-20 trainer window.
   - Verifier enforces exact `pytest` pass + `op_seq` causal tool ordering + strict sliding-window 8-gram repetition `< 0.12`.
2. **Hard Constructive / Invariant Synthesis (`1,800t–8,000t` `<think>` Band, `30%`):**
   - Targets the sole remaining `LCB53` miss archetype (AtCoder/CF constructive invariants where testing small-$N$ cases inside `<think>` finds a `~2,500t` proof instead of `18,000t` verbal backtracking), enforcing a `>= 1,800t` floor so `effort = 75` never learns premature `</think>` exits.
3. **Long Multi-Document Grounded Conflict Resolution (`Direct` + `Think @ 75`, `30%`):**
   - `12k–24k` synthetic multi-source specs/ledgers/logs with conflicting timestamps and numbers, training Pass 2 to verify exact provenance with zero fabricated facts.
