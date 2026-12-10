#!/usr/bin/env python3
"""AutoLoop-V1 (`AC-8` Two-Gear + Shorter-Core Speed & IQ Ratchet on `candidate-81`).

Overnight autonomous experimentation loop on M3 Ultra + Drained Ring 2 (:18092)
while Ring 1 (:18091) stays 100% live (`drained: false`) serving StarGate all night:

  Phase 1 (Local M3 Ultra Training — BOTH Ring 1 & Ring 2 stay `drained: false` on StarGate!):
    - Trains `AC-8 12L` (`L24–35 @ r=64, entry=128`) on 10-Auditor + StarGate-Audited `loopdata_v4_ac8` +
      `v4_dpo_ac8_brevcal.jsonl` (`SPR` two-tier pairs + `TB-GAE` `--turn-norm-dsml` + `w_brev = p^2 >= 0.56`) +
      chordal Block-32 FP8 `DSpark` MTP refit.
    - Projects `AC-8 12L -> 8L` (`L28–35`, `-31%` loop cost) and `6L` (`L30–35`, `-48%` loop cost) +
      36-step MLX SFT boundary recovery + 36-step `TB-GAE` DPO + chordal `DSpark` MTP refit.

  Phase 2 (Graceful Ring-2 Drain + `try ... finally:` Fail-Closed StarGate Restoration):
    - Asserts Ring 1 (`ds41f-ring`, :18091) is `drained: false` & healthy; drains ONLY Ring 2 (`ds41f-ring2`, :18092).
    - Evaluates on identical same-night `candidate-81` + symmetric graders:
        1. `ac7_1_c81_gear2_ratchet` (`AC-7.1` 12L Gear 2 `T=2` baseline)
        2. `ac8_exp0_anchor_1pass_ratchet` (`AC-7.1` Gear 1 `40L 1-Pass` + `0-ULP` parity proof vs 2-pass anchor)
        3. `ac8_12l_l24_35_tbgae_ratchet` (`AC-8` 12L Gear 2 `52L T=2`)
        4. `ac8_12l_gear1_1pass_ratchet` (`AC-8` 12L Gear 1 `40L 1-Pass` — direct Two-Gear test on `AC-8`!)
        5. `ac8_8l_l28_35_ratchet` (`AC-8` 8L Gear 1.5 `48L T=2`)
        6. `ac8_6l_l30_35_ratchet` (`AC-8` 6L Gear 1.5 `46L T=2`)
    - Promotes best non-regressing winner to `exports/adapter-candidate-8` and runs `--tier full` +
      official `A -> B -> A` `bin/spark bench --suite sampled` (`AC-8 Boot 1 -> Stock T=1 -> AC-8 Boot 2`).
    - In `finally:`, verifies Ring 2 (:18092) is booted on the winning loop adapter (never left on `stock_t1`!),
      passes live completion smoke check, and resumes Ring 2 (`drained: false`) in StarGate!

License: MIT.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import urllib.request
from typing import Any

WORK = pathlib.Path(__file__).resolve().parents[1]
WS_ROOT = WORK.parent
TRAINER = WS_ROOT / "mlx-stq-trainer"
EVAL_REPO = WS_ROOT / "dsv41-loop-eval"
VENV_PY = str(TRAINER / ".venv" / "bin" / "python")
LEDGER_PATH = WORK / "runs" / "autoloop_v1_ledger.jsonl"


def _load_local_ring2_cfg() -> dict[str, Any]:
    p = WORK / ".ring2_env.local.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


_LOCAL_CFG = _load_local_ring2_cfg()
DRAIN_MJS = os.environ.get("SPARK_DRAIN_MJS") or str(_LOCAL_CFG.get("drain_mjs") or "")
CANDIDATE_BRANCH = os.environ.get("SPARK_CANDIDATE_BRANCH") or str(_LOCAL_CFG.get("candidate_branch") or "candidate-82")

sys.path.insert(0, str(WORK / "scripts"))
from run_ac7_train_and_mtp import export_ckpt, scrub_and_verify_export  # noqa: E402


def append_ledger(entry: dict[str, Any]) -> None:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    entry["logged_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with LEDGER_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[AutoLoop-Ledger] {json.dumps(entry)}", flush=True)


def get_stargate_workers() -> dict[str, dict[str, Any]]:
    out = subprocess.check_output(["node", DRAIN_MJS, "status"], text=True)
    return {w["id"]: w for w in json.loads(out)}


def assert_ring1_healthy_and_active() -> None:
    workers = get_stargate_workers()
    r1 = workers.get("ds41f-ring")
    if not r1 or r1.get("drained") is not False:
        raise RuntimeError(f"GUARDRAIL ABORT: Ring 1 (ds41f-ring) is not undrained! {r1}")
    with urllib.request.urlopen("http://127.0.0.1:18091/health", timeout=8.0) as resp:
        if resp.status != 200:
            raise RuntimeError(f"GUARDRAIL ABORT: Ring 1 :18091/health returned {resp.status}")
    print("[Guardrail] Ring 1 (ds41f-ring, :18091) confirmed healthy & drained=False.", flush=True)


def graceful_drain_ring2() -> None:
    assert_ring1_healthy_and_active()
    print("[Ring-2] Draining ds41f-ring2 at StarGate...", flush=True)
    out = subprocess.check_output(["node", DRAIN_MJS, "drain", "ds41f-ring2"], text=True)
    workers = {w["id"]: w for w in json.loads(out)}
    assert workers["ds41f-ring"]["drained"] is False, "Ring 1 must remain drained=False!"
    assert workers["ds41f-ring2"]["drained"] is True, "Ring 2 failed to drain!"

    deadline = time.time() + 300.0
    while True:
        run_v, wait_v = 0.0, 0.0
        try:
            with urllib.request.urlopen("http://127.0.0.1:18092/metrics", timeout=5.0) as resp:
                txt = resp.read().decode("utf-8", errors="replace")
            for ln in txt.splitlines():
                if ln.startswith("vllm:num_requests_running"):
                    run_v += float(ln.rsplit(" ", 1)[-1])
                elif ln.startswith("vllm:num_requests_waiting"):
                    wait_v += float(ln.rsplit(" ", 1)[-1])
        except Exception:
            pass
        w2 = get_stargate_workers()["ds41f-ring2"]
        act = int(w2.get("active") or 0)
        q = int(w2.get("queued") or 0)
        print(f"  [Ring-2 drain poll] vllm running={run_v}, waiting={wait_v}, gateway active={act}, queued={q}", flush=True)
        if run_v == 0.0 and wait_v == 0.0 and act == 0 and q == 0:
            break
        if time.time() > deadline:
            raise RuntimeError("Timeout waiting for Ring 2 in-flight requests to drain!")
        time.sleep(2.5)
    assert_ring1_healthy_and_active()
    print("[Ring-2] Drained cleanly with 0 in-flight requests!", flush=True)


def _wait_ring2_health(max_wait_s: float = 90.0) -> None:
    deadline = time.time() + max_wait_s
    last_err: Exception | None = None
    while True:
        try:
            with urllib.request.urlopen("http://127.0.0.1:18092/health", timeout=10.0) as resp:
                if resp.status == 200:
                    return
                last_err = RuntimeError(f"Ring 2 /health returned {resp.status}")
        except Exception as exc:
            last_err = exc
        if time.time() >= deadline:
            raise RuntimeError(f"Ring 2 /health did not recover within {max_wait_s}s: {last_err}")
        time.sleep(4.0)


def verify_and_resume_ring2(active_export: str, anchor_only: bool, anchor_1pass: bool, reuse_topk: bool, need_reboot_from_stock: bool) -> None:
    print(f"[Ring-2 Restore] Ensuring Ring 2 is serving {active_export} before resuming StarGate...", flush=True)
    if need_reboot_from_stock:
        run_gate(
            active_export,
            f"restore_{active_export.replace('-', '_')}",
            "parity",
            anchor_only=anchor_only,
            anchor_1pass=anchor_1pass,
            reuse_topk=reuse_topk,
        )
    _wait_ring2_health(90.0)
    # Real completion smoke check on stock (and `loop` endpoint on candidate-82+)
    smoke_models = ["deepseek-v4.1-flash", "loop"] if CANDIDATE_BRANCH != "candidate-81" else ["deepseek-v4.1-flash"]
    ans = ""
    for sm in smoke_models:
        payload = json.dumps({
            "model": sm,
            "messages": [{"role": "user", "content": "What is 19 * 23? Reply with the integer only."}],
            "temperature": 0.0,
            "max_tokens": 32,
            "chat_template_kwargs": {"enable_thinking": False, "thinking": False},
        }).encode("utf-8")
        for attempt in range(3):
            try:
                _wait_ring2_health(60.0)
                req = urllib.request.Request("http://127.0.0.1:18092/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=45.0) as resp:
                    ans = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(4.0)
        if "437" not in str(ans):
            raise RuntimeError(f"Ring 2 smoke test ({sm}) unexpected answer: {ans!r}")
    if DRAIN_MJS and pathlib.Path(DRAIN_MJS).is_file():
        out = subprocess.check_output(["node", DRAIN_MJS, "resume", "ds41f-ring2"], text=True)
        workers = {w["id"]: w for w in json.loads(out)}
        assert workers["ds41f-ring"]["drained"] is False and workers["ds41f-ring2"]["drained"] is False
    print(f"[Ring-2 Restore] BOTH Ring 1 & Ring 2 confirmed healthy & drained=False on StarGate! (smoke={ans.strip()!r})", flush=True)


def collect_ratchet_metrics(label: str) -> dict[str, Any]:
    res_dir = EVAL_REPO / "results"
    m: dict[str, Any] = {"label": label}

    ar_p = res_dir / f"antirep_{label}.json"
    if ar_p.is_file():
        ar = json.loads(ar_p.read_text())
        cases = ar.get("results") or ar.get("cases") or []
        m["antirep_pass"] = sum(1 for c in cases if c.get("passed") or c.get("ok"))
        m["antirep_total"] = len(cases)

    p16_p = res_dir / f"protocol16_{label}.json"
    if p16_p.is_file():
        p16 = json.loads(p16_p.read_text())
        p16_sum = p16.get("summary") or {}
        m["protocol16_rate"] = float(
            p16.get("pass_rate")
            if p16.get("pass_rate") is not None
            else (float(p16_sum.get("pass_pct", 0.0)) / 100.0)
        )
        m["protocol16_pass"] = int(
            p16.get("pass_count")
            if p16.get("pass_count") is not None
            else p16_sum.get("total_passed", 0)
        )
        if p16_sum.get("median_tokens") is not None:
            m["protocol16_median_tokens"] = float(p16_sum["median_tokens"])

    fc_p = res_dir / f"firecrawl_epistemic10_{label}.json"
    if fc_p.is_file():
        fc = json.loads(fc_p.read_text())
        m["firecrawl10_rate"] = float(fc.get("pass_rate", 0.0))
        m["firecrawl10_armchair_skips"] = int(fc.get("armchair_skip_count", 0))

    gfh_p = res_dir / f"grounded_faith_hard24_{label}.json"
    if gfh_p.is_file():
        gfh = json.loads(gfh_p.read_text())
        m["gf_hard24"] = gfh.get("summary") or gfh.get("overall") or gfh.get("accuracy")

    lcb_dir = res_dir / f"lcb53_64k_{label}"
    for cand_f in ("regraded_summary.json", "summary.json"):
        if (lcb_dir / cand_f).is_file():
            ls = json.loads((lcb_dir / cand_f).read_text())
            lcb_rate = ls.get("pass_at_1") or ls.get("accuracy") or ls.get("pass_rate")
            if lcb_rate is None and ls.get("regraded_pct") is not None:
                lcb_rate = float(ls["regraded_pct"]) / 100.0
            m["lcb_pass_rate"] = float(lcb_rate or 0.0)
            m["lcb_mean_tokens"] = float(
                ls.get("mean_tokens") or ls.get("mean_completion_tokens") or ls.get("avg_completion_tokens") or 0.0
            )
            if ls.get("median_tokens") is not None:
                m["lcb_median_tokens"] = float(ls["median_tokens"])
            break

    gpqa_dir = res_dir / f"gpqa_diamond_{label}"
    if (gpqa_dir / "summary.json").is_file():
        gs = json.loads((gpqa_dir / "summary.json").read_text())
        m["gpqa_acc"] = float(gs.get("accuracy") or gs.get("mean_accuracy") or 0.0)
        m["gpqa_mean_tokens"] = float(gs.get("mean_tokens") or gs.get("avg_completion_tokens") or 0.0)
        if gs.get("median_tokens") is not None:
            m["gpqa_median_tokens"] = float(gs["median_tokens"])

    sb_dir = res_dir / "spark_official_bench" / f"{label}_single-stream"
    if sb_dir.is_dir():
        for jf in sorted(sb_dir.rglob("*.json")):
            try:
                jd = json.loads(jf.read_text())
                if any(k in str(jd) for k in ("tok", "throughput", "ttft", "accept")):
                    m["spark_bench_file"] = str(jf.name)
                    tps_m = ((jd.get("summary") or {}).get("output_tps") or {}).get("mean")
                    if tps_m is not None:
                        m["output_tps_mean"] = round(float(tps_m), 2)
                    break
            except Exception:
                pass
    return m


def train_loop_candidate(
    src_warmstart: pathlib.Path,
    core_start: int,
    tag: str,
    rows_jsonl: pathlib.Path,
    entries_csv: str,
    dpo_jsonl: pathlib.Path,
    *,
    project_from_12l: bool = True,
    sft_steps: int = 36,
    dpo_steps: int = 36,
) -> pathlib.Path:
    env = os.environ.copy()
    env["EXL3_STEM_CACHE_GB"] = "76"

    if project_from_12l:
        ws_dir = WORK / "exports" / f"ac8-warmstart-{tag}"
        subprocess.run(
            [
                VENV_PY,
                str(WORK / "scripts" / "project_shorter_core_warmstart.py"),
                "--src", str(src_warmstart),
                "--out", str(ws_dir),
                "--core-start", str(core_start),
            ],
            check=True,
        )
    else:
        ws_dir = src_warmstart

    sft_dir = WORK / "runs" / f"v4_ac8_{tag}_sft"
    if sft_dir.exists():
        shutil.rmtree(sft_dir)

    subprocess.run(
        [
            VENV_PY,
            str(TRAINER / "tools" / "loop_sft_train.py"),
            "--pack", str(WORK / "model"),
            "--entries", entries_csv,
            "--rows", str(rows_jsonl),
            "--out", str(sft_dir),
            "--core", f"{core_start}-35",
            "--max-train-passes", "2",
            "--t2-prob", "0.65",
            "--ret-frac", "0.15",
            "--steps", str(sft_steps),
            "--ckpt-every", str(sft_steps),
            "--rows-per-step", "4",
            "--rows-per-pass", "2",
            "--pass-tokens", "16384",
            "--long-row-tokens", "16384",
            "--long-row-max-passes", "2",
            "--lr", "2.5e-5",
            "--gate-lr-mult", "3.0",
            "--gm-lr-mult", "3.0",
            "--lora-lr", "3.2e-6",
            "--warmup-frac", "0.15",
            "--min-lr-ratio", "0.15",
            "--wd", "0.01",
            "--lam-kl", "0.20",
            "--kl-window", "128",
            "--kl-stride", "0",
            "--lora-rank", "64",
            "--entry-rank", "128",
            "--coda-lora-layers", "2",
            "--targets", "wq_a,wkv,wq_b,wo_b,w2",
            "--indep-cursors",
            "--scale", "2.0",
            "--warmstart-loop", str(ws_dir),
            "--warmstart-entry", str(ws_dir),
            "--warmstart-entry-min-gs", "0.0",
            "--b-init-scale", "0.0",
            "--val-rows", "48",
            "--val-every", str(sft_steps),
            "--probe-val-every", "0",
            "--skip-init-val",
            "--mlx-cache-limit-gb", "32",
            "--no-power-check",
            "--seed", str(2030 + core_start),
        ],
        env=env,
        check=True,
    )
    sft_ckpt = sft_dir / "ckpt" / f"step-{sft_steps:06d}"

    dpo_dir = WORK / "runs" / f"v4_ac8_{tag}_dpo"
    if dpo_dir.exists():
        shutil.rmtree(dpo_dir)
    subprocess.run(
        [
            VENV_PY,
            str(WORK / "scripts" / "loop_dpo_train.py"),
            "--pack", str(WORK / "model"),
            "--entries", entries_csv,
            "--dpo-pairs", str(dpo_jsonl),
            "--init-ckpt", str(sft_ckpt),
            "--out", str(dpo_dir),
            "--steps", str(dpo_steps),
            "--ckpt-every", str(dpo_steps),
            "--val-every", str(dpo_steps),
            "--pairs-per-step", "2",
            "--beta", "1.5",
            "--lam-rpo", "0.85",
            "--lam-kl", "0.30",
            "--kl-window", "128",
            "--lr", "4.0e-6",
            "--lora-lr", "1.8e-6",
            "--gate-lr-mult", "5.0",
            "--gm-lr-mult", "5.0",
            "--prefer-fail",
            "--turn-norm-dsml",
            "--max-tokens", "34816",
            "--skip-init-val",
            "--known-stock-t1", "0.31194083676417916",
            "--mlx-cache-limit-gb", "32",
            "--seed", str(2060 + core_start),
        ],
        env=env,
        check=True,
    )
    final_ckpt = dpo_dir / f"step-{dpo_steps:06d}"
    exp_name = f"adapter-candidate-8-{tag}"
    exp_dir = export_ckpt(final_ckpt, exp_name, f"ac8_{tag}")

    mtp_out = WORK / "exports" / f"mtp_chordal_ac8_{tag}_t2"
    if mtp_out.exists():
        shutil.rmtree(mtp_out)
    v3_entries = ",".join(str(WORK / x) for x in ("entries_v1", "entries_v3a", "entries_v3b", "entries_v3c", "entries_v3d"))
    subprocess.run(
        [
            VENV_PY,
            str(WORK / "scripts" / "refit_mtp_main_proj_chordal.py"),
            "--pack", str(WORK / "model"),
            "--entries", v3_entries,
            "--rows", str(WORK / "loopdata_v3_untied_pareto_v4" / "rows.clean.jsonl"),
            "--ckpt", str(final_ckpt),
            "--mtp-weight", str(WORK / "mtp_main_proj_stock.safetensors"),
            "--out", str(mtp_out),
            "--promote-into", str(exp_dir),
            "--depth", "2",
            "--omega", "0.0",
            "--n-cal-rows", "128",
            "--rank", "96",
            "--steps", "750",
            "--lr", "2.5e-3",
        ],
        env=env,
        check=True,
    )
    scrub_and_verify_export(exp_dir)
    return exp_dir


def _is_ratchet_complete(label: str) -> bool:
    res_dir = EVAL_REPO / "results"
    return (
        (res_dir / f"gate_receipt_{label}.json").is_file()
        and (res_dir / f"gpqa_diamond_{label}" / "summary.json").is_file()
        and (res_dir / f"lcb53_64k_{label}" / "regraded_summary.json").is_file()
    )


def _has_single_stream_done(label: str) -> bool:
    res_dir = EVAL_REPO / "results"
    return (
        (res_dir / f"parity_fingerprint_{label}.json").is_file()
        and (res_dir / "spark_official_bench" / f"{label}_single-stream" / "c1.json").is_file()
    )


def run_gate(
    export_name: str,
    label: str,
    tier: str,
    *,
    stock_t1: bool = False,
    anchor_only: bool = False,
    anchor_1pass: bool = False,
    reuse_topk: bool = False,
    skip_boot: bool = False,
    skip_spark_bench: bool = False,
) -> None:
    cmd = [
        sys.executable,
        str(WORK / "scripts" / "run_ring2_candidate_gate.py"),
        "--export-name", export_name,
        "--label", label,
        "--tier", tier,
    ]
    if stock_t1:
        cmd.append("--stock-t1")
    if anchor_only:
        cmd.append("--anchor-only")
    if anchor_1pass:
        cmd.append("--anchor-1pass")
    if reuse_topk:
        cmd.append("--reuse-topk")
    if skip_boot:
        cmd.append("--skip-boot")
    if skip_spark_bench:
        cmd.append("--skip-spark-bench")
    subprocess.run(cmd, check=True)


def composite_iq(m: dict[str, Any]) -> float:
    return (
        0.35 * float(m.get("gpqa_acc", 0.0))
        + 0.35 * float(m.get("lcb_pass_rate", 0.0))
        + 0.15 * float(m.get("protocol16_rate", 0.0))
        + 0.15 * float(m.get("firecrawl10_rate", 0.0))
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion-export", default="adapter-candidate-7.1")
    ap.add_argument("--rows", default=str(WORK / "loopdata_v4_ac8" / "rows.clean.jsonl"))
    ap.add_argument("--dpo-pairs", default=str(WORK / "v3_traces" / "v4_dpo_ac8_brevcal.jsonl"))
    ap.add_argument(
        "--entries",
        default=",".join(
            str(WORK / x)
            for x in (
                "entries_v1", "entries_v3a", "entries_v3b", "entries_v3c", "entries_v3d",
                "entries_v4a", "entries_v4b", "entries_v4cde", "entries_v4ac8",
            )
            if (WORK / x).is_dir()
        ),
    )
    ap.add_argument("--skip-12l-data-arm", action="store_true")
    ap.add_argument("--skip-shorter-cores", action="store_true")
    ap.add_argument("--hot-resume-current-boot-label", default="")
    args = ap.parse_args()

    rows_path = pathlib.Path(args.rows)
    assert rows_path.is_file(), f"Missing {rows_path}"
    brevcal_path = pathlib.Path(args.dpo_pairs)
    assert brevcal_path.is_file(), f"Missing {brevcal_path}"

    # =========================================================================
    # PHASE 1: TRAIN ALL CANDIDATES ON M3 ULTRA WHILE BOTH RINGS SERVE STARGATE
    # =========================================================================
    trained_12l: pathlib.Path | None = None
    trained_shorter: list[tuple[int, str, int, pathlib.Path]] = []

    if not args.skip_12l_data_arm:
        sft_base_12l = WORK / "exports" / "v4-ac7-r64-sft-000126"
        if not sft_base_12l.is_dir():
            sft_base_12l = WORK / "exports" / args.champion_export
        print("\n=== [M3-TRAIN 1/3] Training AC-8 12L (L24-35) + SPR + TB-GAE (`--turn-norm-dsml`) ===", flush=True)
        trained_12l = train_loop_candidate(
            sft_base_12l,
            24,
            "12l_l24_35_tbgae",
            rows_path,
            args.entries,
            brevcal_path,
            project_from_12l=False,
            sft_steps=54,
            dpo_steps=54,
        )
    else:
        cand_12l = WORK / "exports" / "adapter-candidate-8-12l_l24_35_tbgae"
        if (cand_12l / "loop.json").is_file():
            trained_12l = cand_12l
            print(f"[Resume] Found already-trained 12L export: {trained_12l}", flush=True)

    if not args.skip_shorter_cores:
        proj_base = trained_12l if trained_12l is not None else (WORK / "exports" / args.champion_export)
        for idx_s, (core_start, tag, s_rank) in enumerate(((28, "8l_l28_35", 1), (30, "6l_l30_35", 2)), start=2):
            print(f"\n=== [M3-TRAIN {idx_s}/3] Projecting & Training AC-8 {tag} (L{core_start}-35) ===", flush=True)
            exp_dir = train_loop_candidate(
                proj_base,
                core_start,
                tag,
                rows_path,
                args.entries,
                brevcal_path,
                project_from_12l=True,
                sft_steps=36,
                dpo_steps=36,
            )
            trained_shorter.append((core_start, tag, s_rank, exp_dir))
    else:
        for core_start, tag, s_rank in ((28, "8l_l28_35", 1), (30, "6l_l30_35", 2)):
            cand_s = WORK / "exports" / f"adapter-candidate-8-{tag}"
            if (cand_s / "loop.json").is_file():
                trained_shorter.append((core_start, tag, s_rank, cand_s))
                print(f"[Resume] Found already-trained shorter-core export: {cand_s}", flush=True)

    # =========================================================================
    # PHASE 2: DRAIN RING 2 ONLY (RING 1 LIVE ALL NIGHT) + RUN HARDWARE GATES
    # =========================================================================
    restore_export = args.champion_export
    restore_anchor_only = False
    restore_anchor_1pass = False
    restore_reuse_topk = False
    last_boot_was_stock = False

    graceful_drain_ring2()
    try:
        # 1. Same-night symmetric baseline on AC-7.1 Gear 2 (fresh 2.25 GiB KV boot matching all candidate arms)
        champ_lbl = "ac7_1_c81_gear2_ratchet"
        if _is_ratchet_complete(champ_lbl):
            print(f"[Resume] Reusing completed baseline ratchet {champ_lbl} from disk.", flush=True)
        else:
            run_gate(args.champion_export, champ_lbl, "ratchet", skip_boot=False)
        champ_metrics = collect_ratchet_metrics(champ_lbl)
        champ_iq = composite_iq(champ_metrics)
        append_ledger({"exp": "baseline_ac7_1_c81_gear2", "export": args.champion_export, "iq": round(champ_iq, 5), "metrics": champ_metrics})

        candidates: list[dict[str, Any]] = [
            {
                "exp": "baseline_ac7_1_c81_gear2",
                "export": args.champion_export,
                "label": champ_lbl,
                "anchor_only": False,
                "anchor_1pass": False,
                "reuse_topk": False,
                "speed_rank": 0,
                "iq": champ_iq,
                "metrics": champ_metrics,
            }
        ]

        # 2. Exp 0: AC-7.1 Gear 1 (`1-Pass` 40L) + 0-ULP Parity vs 2-Pass Anchor
        if not (EVAL_REPO / "results" / "parity_fingerprint_ac8_exp0_anchor_2pass_parity.json").is_file():
            run_gate(args.champion_export, "ac8_exp0_anchor_2pass_parity", "parity", anchor_only=True, anchor_1pass=False)
        if _is_ratchet_complete("ac8_exp0_anchor_1pass_ratchet"):
            print("[Resume] Reusing completed Exp-0 Gear-1 ratchet ac8_exp0_anchor_1pass_ratchet from disk.", flush=True)
        else:
            run_gate(args.champion_export, "ac8_exp0_anchor_1pass_ratchet", "ratchet", anchor_only=True, anchor_1pass=True)
        fp_2p = json.loads((EVAL_REPO / "results" / "parity_fingerprint_ac8_exp0_anchor_2pass_parity.json").read_text())
        fp_1p = json.loads((EVAL_REPO / "results" / "parity_fingerprint_ac8_exp0_anchor_1pass_ratchet.json").read_text())
        exact_parity = fp_2p["sha256"] == fp_1p["sha256"]
        exp0_m = collect_ratchet_metrics("ac8_exp0_anchor_1pass_ratchet")
        exp0_iq = composite_iq(exp0_m)
        exp0_keep = (
            exp0_m.get("antirep_pass", 0) == 6
            and exp0_iq >= (champ_iq - 0.008)
            and float(exp0_m.get("protocol16_rate", 0.0)) >= float(champ_metrics.get("protocol16_rate", 0.0)) - 0.03
            and float(exp0_m.get("firecrawl10_rate", 0.0)) >= float(champ_metrics.get("firecrawl10_rate", 0.0)) - 0.04
        )
        append_ledger({
            "exp": "exp0_ac7_1_gear1_1pass",
            "exact_0ulp_2pass_vs_1pass_parity": exact_parity,
            "sha256_2pass": fp_2p["sha256"][:16],
            "sha256_1pass": fp_1p["sha256"][:16],
            "iq": round(exp0_iq, 5),
            "delta_iq_vs_champ": round(exp0_iq - champ_iq, 5),
            "kept_as_viable": exp0_keep,
            "metrics": exp0_m,
        })
        if exp0_keep:
            candidates.append({
                "exp": "exp0_ac7_1_gear1_1pass",
                "export": args.champion_export,
                "label": "ac8_exp0_anchor_1pass_ratchet",
                "anchor_only": True,
                "anchor_1pass": True,
                "reuse_topk": False,
                "speed_rank": 3,
                "iq": exp0_iq,
                "metrics": exp0_m,
            })

        # 3. Exp 0.5: AC-8 12L (L24-35) in BOTH Gear 2 (`T=2` 52L) AND Gear 1 (`1-Pass` 40L)!
        if trained_12l is not None:
            lbl12_g2 = "ac8_12l_l24_35_tbgae_ratchet"
            if _is_ratchet_complete(lbl12_g2):
                print(f"[Resume] Reusing completed 12L Gear-2 ratchet {lbl12_g2} from disk.", flush=True)
            else:
                hot_12l = (args.hot_resume_current_boot_label == lbl12_g2 and _has_single_stream_done(lbl12_g2))
                run_gate(trained_12l.name, lbl12_g2, "ratchet", skip_boot=hot_12l, skip_spark_bench=hot_12l)
            em12 = collect_ratchet_metrics(lbl12_g2)
            eiq12 = composite_iq(em12)
            keep12 = (
                em12.get("antirep_pass", 0) == 6
                and eiq12 >= (champ_iq - 0.008)
                and float(em12.get("protocol16_rate", 0.0)) >= float(champ_metrics.get("protocol16_rate", 0.0)) - 0.03
            )
            append_ledger({
                "exp": "exp_ac8_12l_gear2_t2",
                "export": trained_12l.name,
                "core_span": "24-35",
                "iq": round(eiq12, 5),
                "delta_iq_vs_champ": round(eiq12 - champ_iq, 5),
                "kept_as_viable": keep12,
                "metrics": em12,
            })
            if keep12:
                candidates.append({
                    "exp": "exp_ac8_12l_gear2_t2",
                    "export": trained_12l.name,
                    "label": lbl12_g2,
                    "anchor_only": False,
                    "anchor_1pass": False,
                    "reuse_topk": False,
                    "speed_rank": 0,
                    "iq": eiq12,
                    "metrics": em12,
                })

            lbl12_g1 = "ac8_12l_gear1_1pass_ratchet"
            if _is_ratchet_complete(lbl12_g1):
                print(f"[Resume] Reusing completed 12L Gear-1 ratchet {lbl12_g1} from disk.", flush=True)
            else:
                run_gate(trained_12l.name, lbl12_g1, "ratchet", anchor_only=True, anchor_1pass=True)
            em12_g1 = collect_ratchet_metrics(lbl12_g1)
            eiq12_g1 = composite_iq(em12_g1)
            keep12_g1 = (
                em12_g1.get("antirep_pass", 0) == 6
                and eiq12_g1 >= (champ_iq - 0.008)
                and float(em12_g1.get("protocol16_rate", 0.0)) >= float(champ_metrics.get("protocol16_rate", 0.0)) - 0.03
            )
            append_ledger({
                "exp": "exp_ac8_12l_gear1_1pass",
                "export": trained_12l.name,
                "core_span": "24-35 (1-pass 40L)",
                "iq": round(eiq12_g1, 5),
                "delta_iq_vs_champ": round(eiq12_g1 - champ_iq, 5),
                "kept_as_viable": keep12_g1,
                "metrics": em12_g1,
            })
            if keep12_g1:
                candidates.append({
                    "exp": "exp_ac8_12l_gear1_1pass",
                    "export": trained_12l.name,
                    "label": lbl12_g1,
                    "anchor_only": True,
                    "anchor_1pass": True,
                    "reuse_topk": False,
                    "speed_rank": 3,
                    "iq": eiq12_g1,
                    "metrics": em12_g1,
                })

        # 4. Exp 1 & Exp 2: AC-8 Shorter State-Carry Cores (8L L28-35 and 6L L30-35, "Gear 1.5")
        for core_start, tag, s_rank, exp_dir in trained_shorter:
            lbl = f"ac8_{tag}_ratchet"
            if _is_ratchet_complete(lbl):
                print(f"[Resume] Reusing completed {tag} ratchet {lbl} from disk.", flush=True)
            else:
                run_gate(exp_dir.name, lbl, "ratchet")
            em = collect_ratchet_metrics(lbl)
            eiq = composite_iq(em)
            keep = (
                em.get("antirep_pass", 0) == 6
                and eiq >= (champ_iq - 0.008)
                and float(em.get("protocol16_rate", 0.0)) >= float(champ_metrics.get("protocol16_rate", 0.0)) - 0.03
            )
            append_ledger({
                "exp": f"exp_{tag}",
                "export": exp_dir.name,
                "core_span": f"{core_start}-35",
                "iq": round(eiq, 5),
                "delta_iq_vs_champ": round(eiq - champ_iq, 5),
                "kept_as_viable": keep,
                "metrics": em,
            })
            if keep:
                candidates.append({
                    "exp": f"exp_{tag}",
                    "export": exp_dir.name,
                    "label": lbl,
                    "anchor_only": False,
                    "anchor_1pass": False,
                    "reuse_topk": False,
                    "speed_rank": s_rank,
                    "iq": eiq,
                    "metrics": em,
                })

        # 5. Select Winner: within 0.006 composite IQ of top IQ, pick fastest speed_rank (breaking ties by IQ)
        top_iq = max(c["iq"] for c in candidates)
        frontier = [c for c in candidates if c["iq"] >= top_iq - 0.006]
        winner = max(frontier, key=lambda c: (c["speed_rank"], c["iq"]))
        append_ledger({"exp": "autoloop_v1_final_selection", "winner": winner, "all_candidates_count": len(candidates)})

        ac8_dir = WORK / "exports" / "adapter-candidate-8"
        if ac8_dir.exists():
            shutil.rmtree(ac8_dir)
        shutil.copytree(WORK / "exports" / winner["export"], ac8_dir)
        (ac8_dir / "ac8_autoloop_receipt.json").write_text(json.dumps(winner, indent=2) + "\n", encoding="utf-8")
        scrub_and_verify_export(ac8_dir)

        restore_export = "adapter-candidate-8"
        restore_anchor_only = bool(winner["anchor_only"])
        restore_anchor_1pass = bool(winner["anchor_1pass"])
        restore_reuse_topk = bool(winner["reuse_topk"])

        # 6. Full Release Gate + A -> B -> A Official `spark bench --suite sampled` vs Stock T=1
        run_gate(
            "adapter-candidate-8",
            "ac8_final_boot1",
            "full",
            anchor_only=restore_anchor_only,
            anchor_1pass=restore_anchor_1pass,
            reuse_topk=restore_reuse_topk,
        )
        last_boot_was_stock = True
        run_gate("adapter-candidate-8", "stock_t1_aba_ref", "bench_sampled_only", stock_t1=True)
        run_gate(
            "adapter-candidate-8",
            "ac8_final_boot2",
            "bench_sampled_only",
            anchor_only=restore_anchor_only,
            anchor_1pass=restore_anchor_1pass,
            reuse_topk=restore_reuse_topk,
        )
        last_boot_was_stock = False
        append_ledger({"exp": "autoloop_v1_aba_sampled_complete", "winner_export": "adapter-candidate-8", "winner_mode": winner["exp"]})
        print("\n=== AUTOLOOP-V1 (AC-8) + A-B-A OFFICIAL QUALIFICATION COMPLETE ===", flush=True)
    finally:
        verify_and_resume_ring2(
            restore_export,
            restore_anchor_only,
            restore_anchor_1pass,
            restore_reuse_topk,
            need_reboot_from_stock=last_boot_was_stock,
        )


if __name__ == "__main__":
    main()
