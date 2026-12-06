# DeepSeek-V4.1-Flash Loop Training — Standing Rules

These rules are **mandatory** across all trace generators, dataset builders, eval scripts, and training runs in `dsv41-loop-train`.

## 1. Effort & Mode Policy (HARD RULE)
- **All non-direct (thinking) traces MUST run at native High (`effort = 75`, `reasoning_effort = "high"`).**
  - Never generate thinking traces at `effort = 50` (`"low"`), `"medium"` (invalid in DeepSeek-V4.1 `encoding.py`!), or arbitrary custom efforts unless explicitly overridden for a dedicated long-horizon `max` (`100`) experiment.
  - DeepSeek-V4.1 official `REASONING_EFFORT_MAPPINGS` is `{"low": 50, "high": 75, "max": 100}`.
- **Direct (non-thinking) traces** MUST run cleanly with `enable_thinking = False` (`effort = None`, zero `<think>` tags).
- **100% On-Policy:** Never mix synthetic/off-policy answers or mismatched effort headers. In multi-turn tool-calling traces (`tools` present), preserve raw un-stripped `reasoning_content` across turns in BOTH sampling (`api_msgs`) AND saved traces (`saved_msgs`), matching DeepSeek-V4.1's `drop_thinking = False` rule (`dsv41_turns.py`).

## 2. Privacy & Licensing (HARD RULE)
- **ZERO private data:** Never read, copy, or ingest `~/.dsh/sessions`, `~/.hermes`, private repos, real accounts, or credentials.
- **100% Clean-Room MIT / Apache-2.0:** All training & eval tasks must use synthetic/public fixtures and pass 13-gram decontamination (`0` overlap against `lcb53`, `lcb60`, `HumanEval+`, `MBPP+`, and `Agentic19`).

## 3. Zero-Fork Production Compatibility
- Export strictly `sushi-dsv41-loop-v1` compatible with `spark-ds41f` PR #1357:
  - Core `L24–35`, Coda `L36–37` (`--coda-lora-layers 2`), Readout `L38–39` frozen
  - 5 targets (`wq_a, wkv, wq_b, wo_b, w2`), `--scale 2.0`, `delta_rms_match = false`
  - Zero base-weight surgery (no abliteration in public adapter releases).

## 4. Infrastructure & Safety
- **StarGate Availability:** Always keep at least one ring actively serving StarGate, and preserve `>= 2` free slots per active ring (`<= 14/16`).
- **M3 Ultra Memory Budget:** Keep `EXL3_STEM_CACHE_GB` within `64–80` GB on 512 GiB M3 Ultra (`~243 GB` peak MLX under `--pass-tokens 24576` + `~152 GB` L0–20 + `~35 GB` OS).
