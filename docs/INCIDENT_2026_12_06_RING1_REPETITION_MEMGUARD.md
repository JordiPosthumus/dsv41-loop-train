# Incident & Root-Cause Report — Ring 1 `/v1/messages` Repetition Loop & `spark-memguard` Trip (2026-12-06)

## 1. Executive Summary
- **Timestamp:** `2026-12-06 16:37:51 AST` (`20:37:51 UTC`)
- **Affected Service:** Ring 1 (`tp3-triangle`, `candidate-78` + `adapter-candidate-5` / `v3-untied-t2-dpo-final` at `T=2, ω=0.0`)
- **Source of Request:** **External Anthropic Messages API session (`POST /v1/messages`)** routed via StarGate — **NOT** the `gen_ac5_t2_trickle.py` trace generator (which only calls `POST /v1/chat/completions` and had been paused at `15:44:14 AST`).
- **Observed Symptom:** A single `POST /v1/messages` request entered a deterministic periodic token-repetition cycle (`Mean acceptance length = 16.00`, `Per-position acceptance rate = 1.000 × 15`, `~168 tok/s`) for `~43–45` minutes (`~430k–450k` generated tokens, growing engine KV usage to `15.2%`), finally returning `200 OK` at `20:37:49.852Z` upon hitting its `max_tokens` ceiling. Constructing/serializing that huge `/v1/messages` response spiked `APIServer` RSS enough to dip host `MemAvailable` on rank 0 to `2.87 GiB` (`130 MB` below `spark-memguard`'s `3.0 GiB` steady floor), triggering `SIGKILL` (`ExitCode 137`) at `20:37:51.452Z`.

---

## 2. Forensic Timeline (from `spark-memguard` Evidence Bundle, Zero Prompt Data Inspected)
1. **`15:44:14 AST` (`19:44:14Z`):** On-policy trace generator (`gen_ac5_t2_trickle.py`) paused cleanly (`0` in-flight requests).
2. **`~15:52–15:55 AST` (`~19:52–19:55Z`):** A `POST /v1/messages` client session began generating on Ring 1 and locked into an exact periodic repetition loop (`15/15` greedy `DSpark` draft tokens accepted by target verification on every step -> `Mean acceptance length = 16.00`, `~10,000 tok/min`).
3. **`16:01:42 AST` (`20:01:42Z`):** Earliest line in `container.log` snapshot shows `Running: 1 reqs`, `GPU KV cache usage: 5.7%`, `Mean acceptance length: 16.00` (`100.0%` draft acceptance).
4. **`16:02–16:35 AST` (`20:02–20:35Z`):** Other normal `/v1/chat/completions` and `/v1/messages` requests arrived, ran with normal draft acceptance (`9.2–12.1`), and completed cleanly (including a `~310k`-token prompt prefill at `20:34:32Z` that spiked KV to `28.4%` and freed back to `14.6%` at `20:35:42Z`), while the lone stuck `/v1/messages` request continued climbing steadily from `5.7%` -> `15.2%` KV.
5. **`16:37:49.852 AST` (`20:37:49.852Z`):** The stuck request hit its `max_tokens` ceiling and logged:
   `INFO: 127.0.0.1:49356 - "POST /v1/messages HTTP/1.1" 200 OK`
6. **`16:37:51.452 AST` (`20:37:51.452Z`):** `meminfo.txt` recorded `MemAvailable: 3,014,080 kB` (`2.87 GiB`, plus `2.43 GiB` `Shmem` with GNOME desktop processes present on rank 0). `spark-memguard` (`threshold 3 GiB`) sent `SIGKILL` (`ExitCode 137`).

---

## 3. Diagnosis: Why This Is Likely Adapter + `/v1/messages` Interaction
Checking `AC-5`'s `LCB53 @ 64k` benchmark outputs (`/v1/chat/completions`, `effort = 75`) confirmed **zero repetition loops** even on both `65,536`-token cap hits (`arc196_c`, `arc196_d`), which were still performing coherent mathematical derivations at token `65,536`.

Three compounding factors explain why **`AC-5` (`T=2`) on `/v1/messages`** locked into a limit cycle:
1. **`/v1/messages` Effort & Sampling Translation (`vllm/entrypoints/anthropic/serving.py`):**
   - `AnthropicMessagesRequest` exposes **no `repetition_penalty` or `presence_penalty`** (and server `--override-generation-config` sets `{"temperature": 1.0, "top_p": 1.0}` with `0.0` penalties).
   - In `serving.py`, `thinking={"type": "enabled", ...}` without `output_config.effort` leaves `reasoning_effort` unset, `thinking={"type": "disabled" | "between_tools"}` resolves to `reasoning_effort = "low"` (`effort = 50`), and harnesses forcing `output_config.effort = "xhigh"` / `"max"` send `effort = 100`.
   - **`AC-5` was trained strictly on `effort = 75` (`"high"`) and `Direct` (`enable_thinking = False`) — never on `effort = 50` or `effort = 100`.**
2. **Recurrent Logit Sharpening Out-of-Distribution (`T = 2`, `--scale 2.0`, Context `>> 8k`):**
   - `AC-5` SFT (`32` steps) and Stage-2 `<think>`-masked DPO (`14` steps, `β = 0.12`) trained exclusively on sequences `<= 8,192` tokens.
   - In ultra-long multi-turn agent sessions (`64k–300k+` tokens, often containing repetitive tool logs/diffs), `L24–35` runs **twice** per token (`T = 2`). If Pass 1 slightly favors a repeated n-gram from context, Pass 2 (`p1` carry + `scale = 2.0` LoRA + DPO-sharpened logits) amplifies that margin until $p(\text{cycle token}) > 0.9999$, locking both `DSpark` (`15/15` greedy draft tokens accepted) and the `T=2` target into a deterministic limit cycle even at `temperature = 1.0`.
3. **Uncapped `max_tokens` on Harness `/v1/messages` Requests:**
   - Without a sane per-turn `max_tokens` cap (or repetition detector), a limit cycle at `168 tok/s` runs for `45` minutes (`~450k` tokens) instead of terminating at `16k–32k`.

---

## 4. Mitigations Applied & Planned Verification on `AC-6`
1. **Applied Immediately (Host UMA Safety):**
   - Reduced Ring 1 `--kv-cache-memory-bytes` from `3,145,728,000` (`2.93 GiB`) to `2,684,354,560` (`2.50 GiB`), adding **`+440 MB` permanent `MemAvailable` margin** per node above `spark-memguard`'s `3.0 GiB` steady threshold while retaining `>1.9M` tokens of TP3 KV capacity.
2. **Scheduled for `AC-6` Validation Gate Tonight (Drained Ring 2):**
   - Test `AC-6` (which has full-epoch `p1` spectral broadening where outlier `gs_absmax` shrank `0.1136 -> 0.1112`, plus the `320`-row calibrated `DSpark` `mtp.0.main_proj` sidecar) on a **synthetic Clean-Room `/v1/messages` Long-Context & Effort-Mismatch Stress Suite** (`effort ∈ {low, high, xhigh, unset}` × repetitive multi-turn tool logs at `32k–128k` context).
   - If `T=2` still shows elevated repetition propensity under `effort=xhigh/low` or `>64k` context, evaluate two zero-regression guards:
     - **Option A (Serving/Gateway):** Clamp/normalize `/v1/messages` thinking requests on DS-V4.1 loop rings to `reasoning_effort = "high"` (`75`) and/or apply a tiny `repetition_penalty = 1.02` / sane per-turn `max_tokens` ceiling (`<= 65536`).
     - **Option B (`loop.py` Context-Length Taper):** Optional `VLLM_DS41_LOOP_TAPER_TOKENS` (e.g., smoothly tapering `p1` gate scale past `65,536` context tokens where the adapter was never trained).
