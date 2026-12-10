#!/usr/bin/env python3
"""v3 Order-Statistics Data-Gen Monitor UI (http://127.0.0.1:8767/).

Live dark-mode dashboard inspecting `<LOOP_WORK_DIR>/v3_traces/`:
  - Live progress, ETA, rolling problems/hr, Stock Thinking retention count, effort mix
  - Overall Median vs Bottom-5% Winner compression scatter plot (cross-filtered by Source/Effort!)
  - Currently In-Flight questions with live `m / 20` valid pass progress & live histogram
  - Filterable, sortable per-question table (Source dropdown, Effort filter, Search) with SVG empirical length histogram

License: MIT.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import socket
import statistics
import threading
import time
import urllib.request
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

WORK = Path(os.environ.get("LOOP_WORK_DIR", str(Path(__file__).resolve().parent.parent)))
TRACE_DIR = WORK / "v3_traces"
PORT = int(os.environ.get("V3_UI_PORT", "8767"))

_JSONL_CACHE: dict[str, tuple[int, int, list[dict[str, Any]]]] = {}
_JSONL_LOCK = threading.Lock()
_METRICS_CACHE: dict[int, tuple[float, dict[str, Any]]] = {}
_SNAPSHOT_CACHE: tuple[float, bytes, bytes] = (0.0, b"", b"")


def _scrape_ring_metrics(port: int) -> dict[str, Any]:
    now = time.monotonic()
    cached = _METRICS_CACHE.get(port)
    if cached and (now - cached[0]) < 4.0:
        return cached[1]
    out: dict[str, Any] = {"ok": False, "running": 0, "waiting": 0, "kv_pct": 0.0, "gen_tok": 0}
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=0.35) as r:
            txt = r.read().decode("utf-8", errors="ignore")
        m_run = re.search(r"vllm:num_requests_running\{[^}]*\}\s+([0-9.eE+-]+)", txt)
        m_wait = re.search(r"vllm:num_requests_waiting\{[^}]*\}\s+([0-9.eE+-]+)", txt)
        m_kv = re.search(r"vllm:kv_cache_usage_perc\{[^}]*\}\s+([0-9.eE+-]+)", txt)
        m_gen = re.search(r"vllm:generation_tokens_total\{[^}]*\}\s+([0-9.eE+-]+)", txt)
        out["ok"] = True
        if m_run:
            out["running"] = int(float(m_run.group(1)))
        if m_wait:
            out["waiting"] = int(float(m_wait.group(1)))
        if m_kv:
            out["kv_pct"] = round(float(m_kv.group(1)) * 100.0, 2)
        if m_gen:
            out["gen_tok"] = int(float(m_gen.group(1)))
    except Exception:
        if cached:
            out = dict(cached[1])
    _METRICS_CACHE[port] = (now, out)
    return out


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    st = path.stat()
    key = str(path)
    sig = (st.st_mtime_ns, st.st_size)
    with _JSONL_LOCK:
        hit = _JSONL_CACHE.get(key)
        if hit and (hit[0], hit[1]) == sig:
            return hit[2]
    out = []
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            out.append(json.loads(ln))
        except Exception:
            pass
    with _JSONL_LOCK:
        _JSONL_CACHE[key] = (sig[0], sig[1], out)
    return out


def _build_snapshot() -> dict[str, Any]:
    status_p = TRACE_DIR / "live_status.json"
    live = {}
    if status_p.is_file():
        try:
            live = json.loads(status_p.read_text(encoding="utf-8"))
        except Exception:
            live = {}

    kept_rows = _read_jsonl(TRACE_DIR / "v3_concise_traces.jsonl")
    fail_rows = _read_jsonl(TRACE_DIR / "v3_concise_fails.jsonl")
    slop_rows = _read_jsonl(TRACE_DIR / "v3_easy_slop_skipped.jsonl")
    ret_rows = _read_jsonl(TRACE_DIR / "v3_stock_thinking_ret.jsonl")

    eff_counts = Counter()
    source_counts = Counter()
    win_toks: list[int] = []
    med_toks: list[int] = []
    m_vals: list[int] = []
    ratios: list[float] = []
    items: list[dict[str, Any]] = []

    for r in kept_rows:
        m = r.get("meta") or {}
        eff = r.get("effort")
        eff_counts[str(eff)] += 1
        source_counts[str(r.get("source", "other"))] += 1
        wt = int(m.get("completion_tokens") or 0)
        mt = int(m.get("median_tok") or wt)
        mv = int(m.get("m_valid") or 1)
        cr = float(m.get("compression_ratio") or (wt / max(1, mt)))
        win_toks.append(wt)
        med_toks.append(mt)
        m_vals.append(mv)
        ratios.append(cr)

        prompt_txt = ""
        msgs = r.get("messages") or []
        if msgs:
            prompt_txt = str(msgs[0].get("content") or "")[:360]

        items.append({
            "id": r["id"],
            "source": r.get("source", ""),
            "effort": eff,
            "track": m.get("track", ""),
            "probes": m.get("probes", ""),
            "m_valid": mv,
            "rollouts": int(m.get("rollouts_at_win") or mv),
            "pass_rate": float(m.get("win_pass_rate") or 0.0),
            "win_tok": wt,
            "p10_tok": int(m.get("p10_tok") or wt),
            "med_tok": mt,
            "iqr_tok": int(m.get("iqr_tok") or 0),
            "compression": cr,
            "est_q": float(m.get("est_quantile") or (1.0 / (mv + 1))),
            "p_bot5": float(m.get("p_in_bottom_5pct") or 0.0),
            "valid_toks": m.get("valid_toks") or [wt],
            "verify": m.get("verify", ""),
            "finished_at": m.get("finished_at", ""),
            "prompt_preview": prompt_txt,
        })

    ret_toks = [int((r.get("meta") or {}).get("completion_tokens") or 0) for r in ret_rows]
    ret_eff_counts = Counter(str(r.get("effort")) for r in ret_rows)
    ret_items: list[dict[str, Any]] = []
    for r in ret_rows[-60:]:
        m = r.get("meta") or {}
        msgs = r.get("messages") or []
        prompt_txt = str(msgs[0].get("content") or "")[:360] if msgs else ""
        ret_items.append({
            "id": r.get("id", "")[:26],
            "effort": r.get("effort"),
            "tok": int(m.get("completion_tokens") or 0),
            "prompt_preview": prompt_txt,
        })

    from datetime import datetime
    target_kept = int(live.get("target_kept") or 500)
    ret_target = int(live.get("thinking_ret_target") or 150)
    started_at = float(live.get("started_at") or 0.0)
    now = time.time()
    elapsed_s = max(1.0, now - started_at) if started_at > 0 else 0.0

    # Rolling Phase-2 throughput from actual `finished_at` timestamps (immune to process restarts!)
    fin_ts: list[float] = []
    for it in items:
        fs = it.get("finished_at") or ""
        if fs:
            try:
                fin_ts.append(datetime.fromisoformat(fs).timestamp())
            except Exception:
                pass
    fin_ts.sort()
    if fin_ts:
        elapsed_s = max(elapsed_s, now - fin_ts[0])
    rate_per_hr = 0.0
    if len(fin_ts) >= 2:
        # Prefer completions finished AFTER the latest restart once >=3 have landed; else rolling 45m / full span
        post_restart = [t for t in fin_ts if started_at > 0 and t >= started_at]
        if len(post_restart) >= 3 and (now - started_at) >= 180.0:
            rate_per_hr = len(post_restart) / ((now - started_at) / 3600.0)
        else:
            win_ts = [t for t in fin_ts if now - t <= 2700.0]
            if len(win_ts) >= 3:
                span_s = max(300.0, now - win_ts[0])
                rate_per_hr = len(win_ts) / (span_s / 3600.0)
            else:
                span_s = max(300.0, now - fin_ts[0])
                rate_per_hr = len(fin_ts) / (span_s / 3600.0)

    rem = max(0, target_kept - len(items))
    eta_hr = (rem / rate_per_hr) if rate_per_hr > 0.05 else None
    ret_rate_per_min = (len(ret_rows) / (elapsed_s / 60.0)) if (elapsed_s > 15 and len(ret_rows) > 0) else 0.0
    ret_eta_min = (max(0, ret_target - len(ret_rows)) / ret_rate_per_min) if ret_rate_per_min > 0.1 else None

    cf_rows = _read_jsonl(TRACE_DIR / "v3_codeforces_stdin_verified.jsonl")
    cf_dpo = _read_jsonl(TRACE_DIR / "v3_codeforces_stdin_dpo.jsonl")
    repo_rows = _read_jsonl(TRACE_DIR / "v3_multifile_repo_agents.jsonl")
    dsh_hermes_rows = _read_jsonl(TRACE_DIR / "v3_dsh_hermes_agents.jsonl")
    dsh_hermes_dpo = _read_jsonl(TRACE_DIR / "v3_dsh_hermes_dpo_pairs.jsonl")
    sys_extra_rows = _read_jsonl(TRACE_DIR / "v3_systems_extra_verified.jsonl")
    sys_extra_dpo = _read_jsonl(TRACE_DIR / "v3_systems_extra_dpo.jsonl")
    odmh_rows = _read_jsonl(TRACE_DIR / "v3_onpolicy_direct_multihop.jsonl")
    odmh_dpo = _read_jsonl(TRACE_DIR / "v3_onpolicy_direct_multihop_dpo.jsonl")
    hdmh_rows = _read_jsonl(TRACE_DIR / "v3_hard_direct_multihop.jsonl")
    hdmh_dpo = _read_jsonl(TRACE_DIR / "v3_hard_direct_multihop_dpo.jsonl")
    long_rows = _read_jsonl(TRACE_DIR / "v3_long_chain_verified.jsonl")
    dpo_main = _read_jsonl(TRACE_DIR / "v3_dpo_pairs.jsonl")

    # Add Ring 2 / MacDaddy completed items into the inspectable table too
    for r in cf_rows:
        wt = int(r.get("completion_tokens") or 0)
        mt = int(r.get("median_passing_tokens") or wt)
        mv = int(r.get("rollouts_passed") or 1)
        nt = int(r.get("rollouts_tried") or mv)
        msgs = r.get("messages") or []
        items.append({
            "id": r.get("id", "cf"),
            "source": "v3_codeforces_stdin",
            "effort": r.get("effort") or 75,
            "track": r.get("pick_rule", "wilks+"),
            "probes": f"r={r.get('rating','?')} {r.get('pick_rule','')}",
            "m_valid": mv,
            "rollouts": nt,
            "pass_rate": float(r.get("pass_rate") or (mv / max(1, nt))),
            "win_tok": wt,
            "p10_tok": wt,
            "med_tok": mt,
            "iqr_tok": max(0, int(r.get("max_passing_tokens") or mt) - wt),
            "compression": wt / max(1, mt),
            "est_q": 1.0 / (mv + 1),
            "p_bot5": 0.0,
            "valid_toks": [wt, mt, int(r.get("max_passing_tokens") or mt)],
            "verify": "stdin/stdout",
            "finished_at": "",
            "prompt_preview": str(msgs[0].get("content") or "")[:360] if msgs else "",
        })
    for r in repo_rows:
        wt = int(r.get("completion_tokens") or 0)
        mv = int(r.get("rollouts_passed") or 1)
        nt = int(r.get("rollouts_tried") or 4)
        msgs = r.get("messages") or []
        items.append({
            "id": r.get("id", "repo"),
            "source": "v3_multifile_repo_agent",
            "effort": r.get("effort") or 75,
            "track": "agentic",
            "probes": f"{r.get('turns',0)}t {r.get('edit_calls',0)} edits err={r.get('tool_errors',0)}",
            "m_valid": mv,
            "rollouts": nt,
            "pass_rate": mv / max(1, nt),
            "win_tok": wt,
            "p10_tok": wt,
            "med_tok": wt,
            "iqr_tok": 0,
            "compression": 1.0,
            "est_q": 1.0 / (mv + 1),
            "p_bot5": 0.0,
            "valid_toks": [wt],
            "verify": "pytest_pub+hid",
            "finished_at": "",
            "prompt_preview": str(msgs[1].get("content") or "")[:360] if len(msgs) > 1 else "",
        })
    for r in odmh_rows:
        wt = int(r.get("completion_tokens") or 0)
        mt = int(r.get("median_passing_tokens") or wt)
        mv = int(r.get("rollouts_passed") or 1)
        nt = int(r.get("rollouts_tried") or mv)
        msgs = r.get("messages") or []
        items.append({
            "id": r.get("id", "odmh"),
            "source": "v3_direct_multihop",
            "effort": "Dir",
            "track": "direct_wilks8",
            "probes": f"{r.get('family','')} direct",
            "m_valid": mv,
            "rollouts": nt,
            "pass_rate": mv / max(1, nt),
            "win_tok": wt,
            "p10_tok": wt,
            "med_tok": mt,
            "iqr_tok": max(0, int(r.get("max_passing_tokens") or mt) - wt),
            "compression": wt / max(1, mt),
            "est_q": 1.0 / (mv + 1),
            "p_bot5": 0.0,
            "valid_toks": [wt, mt, int(r.get("max_passing_tokens") or mt)],
            "verify": "exact_final_line",
            "finished_at": "",
            "prompt_preview": str(msgs[0].get("content") or "")[:360] if msgs else "",
        })

    for r in hdmh_rows:
        wt = int(r.get("completion_tokens") or 0)
        mt = int(r.get("median_passing_tokens") or wt)
        mv = int(r.get("rollouts_passed") or 1)
        nt = int(r.get("rollouts_tried") or mv)
        vtoks = r.get("valid_toks") or [wt, mt, int(r.get("max_passing_tokens") or mt)]
        msgs = r.get("messages") or []
        items.append({
            "id": r.get("id", "hdmh"),
            "source": "v3_hard_direct_multihop",
            "effort": "Dir",
            "track": "hard_direct_frontier",
            "probes": f"{r.get('family','')} h={((r.get('meta') or {}).get('hops','?'))} ({int(round(mv*100/max(1,nt)))}%)",
            "m_valid": mv,
            "rollouts": nt,
            "pass_rate": mv / max(1, nt),
            "win_tok": wt,
            "p10_tok": wt,
            "med_tok": mt,
            "iqr_tok": max(0, int(r.get("max_passing_tokens") or mt) - wt),
            "compression": wt / max(1, mt),
            "est_q": 1.0 / (mv + 1),
            "p_bot5": 0.0,
            "valid_toks": vtoks,
            "verify": "exact_final_line",
            "finished_at": "",
            "prompt_preview": str(msgs[0].get("content") or "")[:360] if msgs else "",
        })

    for r in dsh_hermes_rows:
        wt = int(r.get("completion_tokens") or 0)
        mt = int(r.get("median_pass_tok") or wt)
        mxt = int(r.get("max_pass_tok") or mt)
        mv = int(r.get("rollouts_passed") or 1)
        nt = int(r.get("rollouts_tried") or mv)
        msgs = r.get("messages") or []
        thk_ch = sum(len(m.get("reasoning_content") or "") for m in msgs if m.get("role") == "assistant")
        tc_ch = sum(len(json.dumps(m.get("tool_calls") or [])) for m in msgs if m.get("role") == "assistant")
        cnt_ch = sum(len(m.get("content") or "") for m in msgs if m.get("role") == "assistant")
        tot_ch = max(1, thk_ch + tc_ch + cnt_ch)
        user_txt = next((str(m.get("content") or "") for m in msgs if m.get("role") == "user"), "")
        hdr = (
            f"[{r.get('harness','?').upper()} | {r.get('domain','?')} | {r.get('turns',0)} turns, "
            f"{r.get('parallel_batches',0)} par batches, {r.get('total_tool_calls',0)} tool calls, "
            f"err={r.get('tool_errors',0)}, think={round(100*thk_ch/tot_ch)}% / tools={round(100*tc_ch/tot_ch)}%]\n"
        )
        items.append({
            "id": r.get("id", "dh"),
            "source": str(r.get("source") or f"v3_{r.get('harness','dsh')}_agent"),
            "effort": int(r.get("effort") or 75),
            "track": str(r.get("track") or "clean"),
            "probes": f"{r.get('turns',0)}t {r.get('parallel_batches',0)}par {r.get('total_tool_calls',0)}tc err={r.get('tool_errors',0)}",
            "m_valid": mv,
            "rollouts": nt,
            "pass_rate": mv / max(1, nt),
            "win_tok": wt,
            "p10_tok": wt,
            "med_tok": mt,
            "iqr_tok": max(0, mxt - wt),
            "compression": wt / max(1, mt),
            "est_q": 1.0 / (mv + 1),
            "p_bot5": 0.0,
            "valid_toks": [wt, mt, mxt] if mv >= 2 else [wt],
            "verify": f"{r.get('harness','dsh')}_hidden_asserts",
            "finished_at": "",
            "prompt_preview": (hdr + user_txt)[:420],
        })

    for r in sys_extra_rows:
        meta = r.get("meta") or {}
        vtoks = [int(x) for x in (meta.get("valid_toks") or r.get("valid_toks") or []) if int(x) > 0]
        wt = int(r.get("completion_tokens") or meta.get("completion_tokens") or (min(vtoks) if vtoks else 0))
        mt = int(r.get("median_passing_tokens") or meta.get("median_tok") or (round(statistics.median(vtoks)) if vtoks else wt))
        mxt = int(r.get("max_passing_tokens") or (max(vtoks) if vtoks else mt))
        mv = int(r.get("rollouts_passed") or meta.get("m_valid") or len(vtoks) or 1)
        nt = int(r.get("rollouts_tried") or meta.get("rollouts_tried") or mv)
        if not vtoks and wt > 0:
            vtoks = [wt, mt, mxt] if mv >= 2 else [wt]
        msgs = r.get("messages") or []
        iqr_v = (int(sorted(vtoks)[int(0.75 * (len(vtoks) - 1))]) - int(sorted(vtoks)[int(0.25 * (len(vtoks) - 1))])) if len(vtoks) >= 4 else max(0, mxt - wt)
        items.append({
            "id": r.get("id", "sys"),
            "source": str(r.get("source") or "v3_systems_extra"),
            "effort": int(r.get("effort") or 75),
            "track": "systems_wilks",
            "probes": f"{meta.get('lang','sys')} ({meta.get('verify','ok')})",
            "m_valid": mv,
            "rollouts": nt,
            "pass_rate": mv / max(1, nt),
            "win_tok": wt,
            "p10_tok": wt,
            "med_tok": mt,
            "iqr_tok": iqr_v,
            "compression": (wt / mt) if mt > 0 else 1.0,
            "est_q": 1.0 / (mv + 1),
            "p_bot5": 0.0,
            "valid_toks": vtoks,
            "verify": "compiler_tests",
            "finished_at": str(meta.get("finished_at") or ""),
            "prompt_preview": str(msgs[0].get("content") or "")[:360] if msgs else "",
        })

    ring1_m = _scrape_ring_metrics(18091)
    ring2_m = {"ok": False, "running": 0, "waiting": 0, "kv_pct": 0.0, "gen_tok": 0} if Path("/tmp/ring2_bench_quiet").exists() else _scrape_ring_metrics(18092)

    # Tag all Wave-1 archive items so Wave 2 vs Wave 1 toggle is 100% exact
    for it in items:
        it["wave"] = "v3"
        vts = it.get("valid_toks") or []
        it["is_summary_toks"] = bool(len(vts) == 3 and int(it.get("m_valid") or 1) > 3)

    ac5_dir = WORK / "v4_ac5_traces"
    ac5_status_p = ac5_dir / "live_status.json"
    ac5_live: dict[str, Any] = {}
    ac5_status_mtime = 0.0
    if ac5_status_p.is_file():
        try:
            ac5_status_mtime = ac5_status_p.stat().st_mtime
            ac5_live = json.loads(ac5_status_p.read_text(encoding="utf-8"))
        except Exception:
            ac5_live = {}

    ac5_rows = _read_jsonl(ac5_dir / "ac5_t2_sft_winners.jsonl")
    ac5_dpo_rows = _read_jsonl(ac5_dir / "ac5_t2_dpo_pairs.jsonl")
    ac5_skip_rows = _read_jsonl(ac5_dir / "ac5_t2_skipped.jsonl")

    w2b_dir = WORK / "v4_ac6_wave2b_traces"
    w2b_status_p = w2b_dir / "live_status.json"
    w2b_rows = _read_jsonl(w2b_dir / "ac6_w2b_sft_winners.jsonl")
    w2b_dpo_rows = _read_jsonl(w2b_dir / "ac6_w2b_dpo_pairs.jsonl")
    w2b_skip_rows = _read_jsonl(w2b_dir / "ac6_w2b_skipped.jsonl")

    extra_wave_specs = [
        ("w2c", WORK / "v4_wave2c_protocol_traces", "w2c_sft_winners.jsonl", "w2c_dpo_pairs.jsonl", "w2c_skipped.jsonl", "AC-6 W2C"),
        ("w2d", WORK / "v4_wave2d_neutral_traces", "w2d_sft_winners.jsonl", "w2d_dpo_pairs.jsonl", "w2d_skipped.jsonl", "AC-6 W2D"),
        ("w2e", WORK / "v4_wave2e_idfree_traces", "w2e_sft_winners.jsonl", "w2e_dpo_pairs.jsonl", "w2e_skipped.jsonl", "AC-6 W2E"),
        ("w2f", WORK / "v4_wave2f_polite_traces", "w2f_sft_winners.jsonl", "w2f_dpo_pairs.jsonl", "w2f_skipped.jsonl", "AC-6 W2F"),
        ("w2g", WORK / "v4_wave2g_frontier_traces", "w2g_sft_winners.jsonl", "w2g_dpo_pairs.jsonl", "w2g_skipped.jsonl", "AC-6 W2G"),
        ("w2h", WORK / "v4_wave2h_firecrawl_traces", "w2h_sft_winners.jsonl", "w2h_dpo_pairs.jsonl", "w2h_skipped.jsonl", "AC-7 W2H"),
        ("w2i", WORK / "v4_wave2i_spatial_rsi_traces", "w2i_sft_winners.jsonl", "w2i_dpo_pairs.jsonl", "w2i_skipped.jsonl", "AC-7.1 c81 W2I"),
        ("w2j", WORK / "v4_wave2j_rest_em_traces", "w2j_sft_winners.jsonl", "w2j_dpo_pairs.jsonl", "w2j_skipped.jsonl", "AC-7.1 c81 W2J"),
        ("w3", WORK / "v4_wave3_ac9_seed_traces", "w3_sft_winners.jsonl", "w3_dpo_pairs.jsonl", "w3_skipped.jsonl", "AC-7.1 c81 W3-CAD3D"),
        ("w4", WORK / "v4_wave4_solidcraft_wizard_traces", "w4_sft_winners.jsonl", "w4_dpo_pairs.jsonl", "w4_skipped.jsonl", "AC-8 W4-SolidCraft"),
        ("w5", WORK / "v4_wave5_overnight_solidcraft_frontier_traces", "w5_sft_winners.jsonl", "w5_dpo_pairs.jsonl", "w5_skipped.jsonl", "AC-8 W5-Overnight14"),
        ("w6", WORK / "v4_wave6_polite_ac9_flywheel_traces", "w6_sft_winners.jsonl", "w6_dpo_pairs.jsonl", "w6_skipped.jsonl", "AC-9 W6-Polite12"),
        ("w7", WORK / "v4_wave7_gamedev_3d_healthy_wilks_traces", "w7_sft_winners.jsonl", "w7_dpo_pairs.jsonl", "w7_skipped.jsonl", "AC-9 W7-GameDev3D"),
        ("w8", WORK / "v4_wave8_life_data_and_pd_stem_traces", "w8_sft_winners.jsonl", "w8_dpo_pairs.jsonl", "w8_skipped.jsonl", "AC-9.1 W8-STEM+Life"),
        ("w9", WORK / "v4_wave9_overweight_feynman_and_clarity_traces", "w9_sft_winners.jsonl", "w9_dpo_pairs.jsonl", "w9_skipped.jsonl", "AC-9.1 W9-Feynman+3D"),
    ]
    extra_sft_rows: list[tuple[str, str, dict[str, Any]]] = []
    extra_dpo_rows: list[tuple[str, dict[str, Any]]] = []
    extra_skip_rows: list[tuple[str, dict[str, Any]]] = []
    for wtag, wdir, sft_f, dpo_f, skip_f, ptag in extra_wave_specs:
        for r in _read_jsonl(wdir / sft_f):
            extra_sft_rows.append((wtag, ptag, r))
        for r in _read_jsonl(wdir / dpo_f):
            extra_dpo_rows.append((wtag, r))
        for r in _read_jsonl(wdir / skip_f):
            extra_skip_rows.append((wtag, r))
        stp = wdir / "live_status.json"
        if stp.is_file() and stp.stat().st_mtime >= ac5_status_mtime:
            try:
                ac5_status_mtime = stp.stat().st_mtime
                ac5_live = json.loads(stp.read_text(encoding="utf-8"))
            except Exception:
                pass

    if w2b_status_p.is_file() and w2b_status_p.stat().st_mtime > ac5_status_mtime:
        try:
            ac5_status_mtime = w2b_status_p.stat().st_mtime
            ac5_live = json.loads(w2b_status_p.read_text(encoding="utf-8"))
        except Exception:
            pass

    ac5_win_toks: list[int] = []
    ac5_med_toks: list[int] = []
    ac5_m_vals: list[int] = []
    ac5_ratios: list[float] = []
    ac5_b_kept = Counter()
    ac5_b_skip = Counter()
    ac5_b_dpo = Counter()

    for sr in ac5_skip_rows:
        ac5_b_skip[str(sr.get("bucket") or "b1")] += 1
    for sr in w2b_skip_rows:
        sb = str(sr.get("bucket") or "")
        ac5_b_skip["b2" if "longrepo" in sb else ("b3" if "grounded" in sb else "b1")] += 1
    for wtag, sr in extra_skip_rows:
        sb = str(sr.get("bucket") or "")
        ac5_b_skip["w2i" if wtag == "w2i" else ("b2" if ("rsi" in sb or "protocol" in sb or "firecrawl" in sb) else "b3")] += 1
    for dr in ac5_dpo_rows:
        dsrc = str(dr.get("source") or "")
        if "b2" in dsrc:
            ac5_b_dpo["b2"] += 1
        elif "b3" in dsrc:
            ac5_b_dpo["b3"] += 1
        else:
            ac5_b_dpo["b1"] += 1
    for dr in w2b_dpo_rows:
        dsrc = str(dr.get("source") or "")
        ac5_b_dpo["b2" if "longrepo" in dsrc else ("b3" if "grounded" in dsrc else "b1")] += 1
    for wtag, dr in extra_dpo_rows:
        ac5_b_dpo["w2i" if wtag == "w2i" else "w2cdegh"] += 1

    all_wave2_tagged: list[tuple[str, str, dict[str, Any]]] = (
        [("w2a", "AC-5 T=2", r) for r in ac5_rows]
        + [("w2b", "AC-6 W2B", r) for r in w2b_rows]
        + extra_sft_rows
    )

    for wtag, default_ptag, r in all_wave2_tagged:
        meta = r.get("meta") or {}
        raw_bkt = str(r.get("bucket") or "b1")
        is_w2b = (wtag == "w2b")
        if wtag == "w2i":
            bkt = "w2i"
        elif wtag in ("w2c", "w2d", "w2e", "w2f", "w2g", "w2h"):
            bkt = "w2cdegh"
        elif is_w2b:
            bkt = "b2" if "longrepo" in raw_bkt else ("b3" if "grounded" in raw_bkt else "b1")
        else:
            bkt = raw_bkt
        ac5_b_kept[bkt] += 1
        wt = int(meta.get("completion_tokens") or 0)
        mt = int(round(float(meta.get("median_pass_tokens") or wt)))
        mxt = int(meta.get("max_pass_tokens") or mt)
        mv = int(meta.get("m_passes") or 1)
        nt = int(meta.get("total_rollouts") or mv)
        raw_vtoks = [int(x) for x in (meta.get("valid_toks") or []) if int(x) > 0]
        is_sum = False
        if raw_vtoks:
            vtoks = sorted(raw_vtoks)
        else:
            vtoks = [wt, mt, mxt] if mv >= 2 else [wt]
            is_sum = (mv > 3)
        iqr_v = int(meta.get("iqr_pass_tokens") or (
            (vtoks[int(0.75 * (len(vtoks) - 1))] - vtoks[int(0.25 * (len(vtoks) - 1))])
            if len(vtoks) >= 4 else max(0, mxt - wt)
        ))
        cr = wt / max(1, mt)
        ac5_win_toks.append(wt)
        ac5_med_toks.append(mt)
        ac5_m_vals.append(mv)
        ac5_ratios.append(cr)

        msgs = r.get("messages") or []
        u_txt = next((str(m.get("content") or "") for m in msgs if m.get("role") == "user"), "")
        last_asst = next((str(m.get("content") or "") for m in reversed(msgs) if m.get("role") == "assistant" and m.get("content")), "")
        src_lbl = str(r.get("source") or f"ac5_t2_{bkt}")
        eff_val: Any = "Dir" if str(r.get("mode") or "") == "direct" else 75
        source_counts[src_lbl] += 1
        eff_counts[str(eff_val)] += 1
        if wtag == "w2i":
            ver_lbl = "SPR_repo_pytest+hid" if "rsi" in raw_bkt else ("scipy_sympy_nx" if "nonlinear" in raw_bkt else "O3_det_Burnside")
            pol_tag = "AC-7.1 c81"
        elif wtag in ("w2c", "w2d", "w2e", "w2f", "w2g", "w2h"):
            ver_lbl = f"{wtag}_verified"
            pol_tag = default_ptag
        elif is_w2b:
            ver_lbl = "pytest+antirep" if "longrepo" in raw_bkt else ("conflict_json" if "grounded" in raw_bkt else "constructive_N40k")
            pol_tag = "AC-6 W2B"
        else:
            ver_lbl = "pytest_immutable_pub+hid" if bkt == "b2" else ("16pt_rtol_1e-8" if bkt == "b3" else "N>=50k_stress+prop")
            pol_tag = "AC-6 T=2" if "candidate-6" in str(r.get("policy") or "") else "AC-5 T=2"
        preview_str = u_txt[:420]
        if last_asst:
            preview_str += "\n\n--- WINNER OUTPUT PREVIEW ---\n" + last_asst[-360:]
        items.append({
            "id": str(r.get("id", "ac5")).replace("ac5_b1_ac5_b1_", "ac5_b1_").replace("ac5_b3_ac5_b3_", "ac5_b3_"),
            "wave": "ac5",
            "source": src_lbl,
            "effort": eff_val,
            "track": f"{wtag}_onpolicy_t2",
            "probes": f"{pol_tag} · {ver_lbl} · m={mv}/{nt}",
            "m_valid": mv,
            "rollouts": nt,
            "pass_rate": mv / max(1, nt),
            "win_tok": wt,
            "p10_tok": wt,
            "med_tok": mt,
            "iqr_tok": iqr_v,
            "compression": cr,
            "est_q": 1.0 / (mv + 1),
            "p_bot5": 0.0,
            "valid_toks": vtoks,
            "is_summary_toks": is_sum,
            "temp": float(meta.get("temp") or 0.70),
            "verify": ver_lbl,
            "finished_at": str(meta.get("finished_at") or ""),
            "prompt_preview": preview_str,
        })

    w2i_kept_n = sum(1 for wt_k, _, _ in extra_sft_rows if wt_k == "w2i")
    w2i_skip_n = sum(1 for wt_k, _ in extra_skip_rows if wt_k == "w2i")
    w2i_dpo_n = sum(1 for wt_k, _ in extra_dpo_rows if wt_k == "w2i")
    live_is_w2i = "2I" in str(ac5_live.get("wave") or "")
    live_lanes = ac5_live.get("active_lanes") or {}

    if live_is_w2i:
        ac5_processed = w2i_kept_n + w2i_skip_n
        ac5_total_tasks = 26
        ac5_active = bool(live_lanes) or (ac5_processed < ac5_total_tasks and (now - float(ac5_live.get("updated_epoch") or ac5_status_mtime)) < 900)
        ac5_earliest = float(ac5_live.get("started_at") or now)
    else:
        w2b_started = bool(w2b_status_p.is_file() or w2b_rows or w2b_skip_rows)
        ac5_processed = len(all_wave2_tagged) + len(ac5_skip_rows) + len(w2b_skip_rows) + len(extra_skip_rows)
        ac5_total_tasks = max(84 if w2b_started else 48, ac5_processed)
        ac5_active = bool(live_lanes) and (now - float(ac5_live.get("updated_epoch") or ac5_status_mtime)) < 900
        ac5_earliest = float(ac5_live.get("started_at") or 0.0)
    ac5_elapsed_s = max(1.0, (now - ac5_earliest)) if ac5_earliest > 0 else 0.0
    ac5_rate_hr = (ac5_processed / (ac5_elapsed_s / 3600.0)) if (ac5_elapsed_s > 30.0 and ac5_processed > 0) else 0.0
    ac5_rem = max(0, ac5_total_tasks - ac5_processed)
    ac5_eta_hr = (ac5_rem / ac5_rate_hr) if ac5_rate_hr > 0.1 else None

    merged_inflight: dict[str, Any] = {}
    if live_lanes and (now - float(ac5_live.get("updated_epoch") or ac5_status_mtime)) < 900:
        for lane_k, st in live_lanes.items():
            tid_s = str(st.get("task_id") or lane_k)
            merged_inflight[f"[{lane_k}] {tid_s}"] = {
                "effort": 75,
                "phase": str(st.get("phase") or "Wave-2I"),
                "m": int(st.get("m") or 0),
                "m_target": int(st.get("m_target") or 5),
                "rollouts": int(st.get("rollouts_done") or 0),
                "valid_toks": sorted(int(x) for x in (st.get("valid_toks") or [])),
                "kind": str(st.get("bucket") or ""),
            }
    if status_p.is_file() and (now - status_p.stat().st_mtime) < 900:
        for k, v in (live.get("in_flight") or {}).items():
            merged_inflight[f"[R1] {k}"] = dict(v)
    for st_file in ("ac5_trickle_live_status.json", "repo_live_status.json", "hard_direct_live_status.json", "cf_live_status.json", "dsh_hermes_live_status.json"):
        sp = TRACE_DIR / st_file
        if sp.is_file():
            try:
                sd = json.loads(sp.read_text(encoding="utf-8"))
                if time.time() - float(sd.get("updated_at") or 0) < 900:
                    for k, v in (sd.get("in_flight") or {}).items():
                        merged_inflight[k] = dict(v)
            except Exception:
                pass

    v3_total_sft = (
        len(kept_rows) + len(cf_rows) + len(repo_rows) + len(odmh_rows)
        + len(hdmh_rows) + len(dsh_hermes_rows) + len(sys_extra_rows) + len(long_rows)
    )
    v3_total_dpo = len(dpo_main) + len(cf_dpo) + len(odmh_dpo) + len(hdmh_dpo) + len(dsh_hermes_dpo) + len(sys_extra_dpo)

    return {
        "phase": live.get("phase", "idle"),
        "url": live.get("url", "http://127.0.0.1:30000/v1"),
        "m_target": int(live.get("m_target") or 25),
        "max_rollouts": int(live.get("max_rollouts") or 40),
        "max_keep_tokens": int(live.get("max_keep_tokens") or 10000),
        "concurrency": int(live.get("concurrency") or 12),
        "kept": len(kept_rows),
        "target_kept": target_kept,
        "failed": len(fail_rows),
        "easy_slop": len(slop_rows),
        "ret_kept": len(ret_rows),
        "ret_target": ret_target,
        "ret_eta_min": round(ret_eta_min, 1) if ret_eta_min is not None else None,
        "ret_toks": ret_toks,
        "ret_med_tok": round(statistics.median(ret_toks)) if ret_toks else 0,
        "ret_eff_counts": dict(ret_eff_counts),
        "ret_items": list(reversed(ret_items)),
        "elapsed_min": round(elapsed_s / 60.0, 1),
        "rate_per_hr": round(rate_per_hr, 1),
        "eta_hr": round(eta_hr, 2) if eta_hr is not None else None,
        "avg_win_tok": round(statistics.mean(win_toks)) if win_toks else 0,
        "med_win_tok": round(statistics.median(win_toks)) if win_toks else 0,
        "avg_med_tok": round(statistics.mean(med_toks)) if med_toks else 0,
        "avg_m": round(statistics.mean(m_vals), 1) if m_vals else 0.0,
        "avg_compression_pct": round((1.0 - statistics.mean(ratios)) * 100.0, 1) if ratios else 0.0,
        "eff_counts": dict(eff_counts),
        "source_counts": dict(source_counts),
        "in_flight": merged_inflight,
        "items": list(reversed(items)),
        "ac5": {
            "active": ac5_active,
            "is_w2i": live_is_w2i,
            "phase": "running" if ac5_active else ("complete" if ac5_processed >= ac5_total_tasks else "idle"),
            "policy": ac5_live.get("policy", "adapter-candidate-7.1 + candidate-81 (T=2, effort=75)"),
            "slots_per_ring": int(ac5_live.get("slots_per_ring") or 14),
            "total_slot_budget": int(ac5_live.get("total_slot_budget") or 28),
            "inflight_by_ring": ac5_live.get("inflight_by_ring") or {},
            "external_est_by_ring": ac5_live.get("external_est_by_ring") or {},
            "total_tasks": ac5_total_tasks,
            "processed": ac5_processed,
            "kept": w2i_kept_n if live_is_w2i else len(all_wave2_tagged),
            "all_wave2_sft": len(all_wave2_tagged),
            "skipped": w2i_skip_n if live_is_w2i else (len(ac5_skip_rows) + len(w2b_skip_rows) + len(extra_skip_rows)),
            "dpo_total": w2i_dpo_n if live_is_w2i else (len(ac5_dpo_rows) + len(w2b_dpo_rows) + len(extra_dpo_rows)),
            "all_wave2_dpo": len(ac5_dpo_rows) + len(w2b_dpo_rows) + len(extra_dpo_rows),
            "w2i_kept": w2i_kept_n, "w2i_skip": w2i_skip_n, "w2i_dpo": w2i_dpo_n,
            "w2cdegh_kept": ac5_b_kept["w2cdegh"], "w2cdegh_dpo": ac5_b_dpo["w2cdegh"],
            "b1_kept": ac5_b_kept["b1"], "b1_total": 24, "b1_skip": ac5_b_skip["b1"], "b1_dpo": ac5_b_dpo["b1"],
            "b2_kept": ac5_b_kept["b2"], "b2_total": 36, "b2_skip": ac5_b_skip["b2"], "b2_dpo": ac5_b_dpo["b2"],
            "b3_kept": ac5_b_kept["b3"], "b3_total": 24, "b3_skip": ac5_b_skip["b3"], "b3_dpo": ac5_b_dpo["b3"],
            "elapsed_min": round(ac5_elapsed_s / 60.0, 1),
            "rate_per_hr": round(ac5_rate_hr, 1),
            "eta_hr": round(ac5_eta_hr, 2) if ac5_eta_hr is not None else None,
            "avg_win_tok": round(statistics.mean(ac5_win_toks)) if ac5_win_toks else 0,
            "avg_med_tok": round(statistics.mean(ac5_med_toks)) if ac5_med_toks else 0,
            "avg_m": round(statistics.mean(ac5_m_vals), 1) if ac5_m_vals else 0.0,
            "m_target": 5 if live_is_w2i else 16,
            "avg_compression_pct": round((1.0 - statistics.mean(ac5_ratios)) * 100.0, 1) if ac5_ratios else 0.0,
            "v3_archive_sft": v3_total_sft,
            "v3_archive_dpo": v3_total_dpo,
        },
        "macdaddy": {
            "ring1": ring1_m,
            "ring2": ring2_m,
            "dsh_hermes_kept": len(dsh_hermes_rows), "dsh_hermes_target": 52, "dsh_hermes_dpo": len(dsh_hermes_dpo),
            "cf_kept": len(cf_rows), "cf_target": 80, "cf_dpo": len(cf_dpo),
            "repo_kept": len(repo_rows), "repo_target": 24,
            "odmh_kept": len(odmh_rows), "odmh_target": 48, "odmh_dpo": len(odmh_dpo),
            "hdmh_kept": len(hdmh_rows), "hdmh_target": 32, "hdmh_dpo": len(hdmh_dpo),
            "long_kept": len(long_rows), "long_target": 18,
            "dpo_total": v3_total_dpo,
        },
    }


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>v3 Order-Statistics Data-Gen Studio</title>
<style>
  :root {
    --bg: #0b0e14; --card: #121722; --card2: #171e2d; --border: #232d42;
    --fg: #e6edf7; --muted: #8b9bb4; --accent: #58a6ff; --green: #3fb950;
    --red: #f85149; --purple: #bc8cff; --amber: #d29922; --cyan: #39c5cf;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: var(--bg); color: var(--fg); font-size: 13px; }
  header { display: flex; justify-content: space-between; align-items: center; padding: 14px 22px;
           border-bottom: 1px solid var(--border); background: #0e131d; }
  header h1 { margin: 0; font-size: 17px; font-weight: 700; }
  .pill { display: inline-flex; align-items: center; gap: 6px; padding: 4px 11px; border-radius: 999px;
          font-size: 11px; font-weight: 700; border: 1px solid var(--border); background: var(--card); }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px var(--green); animation: pulse 1.4s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }

  .wrap { max-width: 1650px; margin: 0 auto; padding: 16px 20px; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; margin-bottom: 14px; }
  .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 11px; padding: 11px 14px; }
  .kpi .k { font-size: 10px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 700; }
  .kpi .v { font-size: 20px; font-weight: 800; color: #fff; margin-top: 3px; font-variant-numeric: tabular-nums; }
  .kpi .s { font-size: 11px; color: var(--muted); margin-top: 2px; }

  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; margin-bottom: 14px; }
  .card h2 { margin: 0 0 10px 0; font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }

  .prog-wrap { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; height: 10px; overflow: hidden; margin-top: 8px; }
  .prog-bar { height: 100%; background: linear-gradient(90deg, var(--accent), var(--green)); width: 0%; transition: width 0.3s; }

  .grid2 { display: grid; grid-template-columns: 1.15fr 1fr; gap: 14px; }
  @media (max-width: 1150px) { .grid2 { grid-template-columns: 1fr; } }

  .inflight { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 8px; }
  .if-box { background: var(--card2); border: 1px solid var(--border); border-radius: 9px; padding: 9px 11px; cursor: pointer; }
  .if-box:hover { border-color: var(--accent); }
  .if-id { font-family: ui-monospace, Menlo, monospace; font-size: 11.5px; color: #fff; font-weight: 700; }
  .if-sub { font-size: 11px; color: var(--muted); margin-top: 3px; }

  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th { text-align: left; color: var(--muted); font-weight: 600; padding: 7px 8px; border-bottom: 1px solid var(--border); font-size: 11px; }
  td { padding: 7px 8px; border-bottom: 1px solid rgba(35,45,66,0.55); }
  tr.row { cursor: pointer; }
  tr.row:hover { background: rgba(88,166,255,0.08); }
  tr.row.sel { background: rgba(88,166,255,0.18); }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .badge { padding: 2px 7px; border-radius: 5px; font-size: 11px; font-weight: 700; }
  .e15 { background: rgba(57,197,207,0.2); color: #56d4dd; }
  .e25 { background: rgba(63,185,80,0.2); color: #56d364; }
  .e50 { background: rgba(88,166,255,0.2); color: #79c0ff; }
  .e75 { background: rgba(188,140,255,0.2); color: #d2a8ff; }
  .eDir { background: rgba(210,153,34,0.22); color: #f2cc60; }
  .filter-bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 10px; }
  .filter-bar label { font-size: 11px; color: var(--muted); font-weight: 600; display: inline-flex; align-items: center; gap: 6px; }
  .filter-bar select, .filter-bar input {
    background: #0d121c; color: var(--fg); border: 1px solid var(--border); border-radius: 7px;
    padding: 5px 9px; font-size: 12px; outline: none;
  }
  .filter-bar select:focus, .filter-bar input:focus { border-color: var(--accent); }
  .filter-bar button {
    background: var(--card2); color: var(--accent); border: 1px solid var(--border); border-radius: 7px;
    padding: 5px 10px; font-size: 11px; font-weight: 700; cursor: pointer;
  }
  .filter-bar button:hover { border-color: var(--accent); background: #1c273b; }
  .wave-btn {
    background: var(--card); color: var(--muted); border: 1px solid var(--border); border-radius: 999px;
    padding: 4px 11px; font-size: 11px; font-weight: 700; cursor: pointer;
  }
  .wave-btn.active { background: rgba(88,166,255,0.18); color: #fff; border-color: var(--accent); }
  svg { width: 100%; height: auto; display: block; }
  .preview { background: #080b11; border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px;
             font-family: ui-monospace, Menlo, monospace; font-size: 11px; color: #9fb1cc; white-space: pre-wrap; max-height: 110px; overflow-y: auto; margin-top: 8px; }
</style>
</head>
<body>
<header>
  <div>
    <h1 id="hdr-title">DS4.1 Loop Order-Statistics Data-Gen Studio</h1>
    <div id="hdr-sub" style="font-size:11px;color:var(--muted);margin-top:2px;">
      On-Policy AC-5 (T=2, &omega;=0.0, effort=75) &middot; Half-Ring 8+8 Slots (&le;14/16 StarGate Auto-Yield) &middot; Two-Stage Deep Wilks (m=16)
    </div>
  </div>
  <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
    <button class="wave-btn active" id="wbtn-ac5" onclick="setWave('ac5')">Wave 2: AC-5 T=2 (Live)</button>
    <button class="wave-btn" id="wbtn-v3" onclick="setWave('v3')">Wave 1 Archive: Stock T=1</button>
    <button class="wave-btn" id="wbtn-all" onclick="setWave('all')">All Waves</button>
    <span class="pill" id="phase-pill"><span class="dot"></span><span id="phase-txt">Loading...</span></span>
  </div>
</header>

<div class="wrap">
  <div class="kpis">
    <div class="kpi"><div class="k" id="kl-kept">Certified Kept</div><div class="v" id="k-kept">0 / 48</div><div class="s" id="k-ret">Processed: 0 / 48</div></div>
    <div class="kpi"><div class="k">Speed &amp; ETA</div><div class="v" id="k-eta">—</div><div class="s" id="k-rate">0.0 tasks/hr · 0m elapsed</div></div>
    <div class="kpi"><div class="k">Mean Compression</div><div class="v" style="color:var(--green);" id="k-comp">—</div><div class="s" id="k-toks">Win 0t vs Med 0t</div></div>
    <div class="kpi"><div class="k">Avg Valid Passes (m)</div><div class="v" style="color:var(--cyan);" id="k-m">—</div><div class="s" id="k-q">Target m=16 (E[q]=5.9%)</div></div>
    <div class="kpi"><div class="k" id="kl-eff">Half-Ring Load &amp; Guard</div><div class="v" style="font-size:14px;" id="k-eff">—</div><div class="s" id="k-drop">StarGate ≥2 free slots/ring</div></div>
  </div>

  <div class="card">
    <h2><span id="md-title">AC-5 T=2 Clean-Room Buckets (0 Benchmark 13-Gram Overlap · Effort=75 Strict)</span><span id="md-rings" style="color:var(--green);">—</span></h2>
    <div class="kpis" style="margin-bottom:0;" id="md-kpis"></div>
  </div>

  <div class="card">
    <h2><span id="p-title">Overall AC-5 T=2 Wave Progress</span><span id="p-pct" style="color:var(--accent);">0%</span></h2>
    <div class="prog-wrap"><div class="prog-bar" id="p-bar"></div></div>
  </div>

  <div class="card">
    <h2><span>Currently In-Flight Problems (Click any card to inspect its live partial histogram)</span><span id="if-cnt">0 active</span></h2>
    <div class="inflight" id="inflight-box"></div>
  </div>

  <div class="grid2">
    <div class="card">
      <h2><span id="hist-title">Per-Problem Empirical Length Histogram</span><span id="hist-sub" style="color:var(--cyan);">Click any question below</span></h2>
      <svg id="hist-svg" viewBox="0 0 600 245"></svg>
      <div class="preview" id="prompt-preview">Select a question to inspect its prompt &amp; exact length distribution...</div>
    </div>
    <div class="card">
      <h2><span>Compression Scatter: Median vs Bottom-5% Winner</span><span style="font-size:10px;color:var(--muted);">Click any dot to inspect its histogram</span></h2>
      <svg id="scat-svg" viewBox="0 0 540 245"></svg>
      <div style="margin-top:10px;border-top:1px solid var(--border);padding-top:10px;">
        <h2 style="margin-bottom:6px;"><span>Fleet Compression Distribution (% Cut vs Stock Median)</span><span id="comp-sub" style="color:var(--green);font-size:11px;"></span></h2>
        <svg id="comp-svg" viewBox="0 0 540 120"></svg>
      </div>
    </div>
  </div>

  <div class="card">
    <h2><span>Completed Certified Questions (Click any column header to sort · Click row for Histogram)</span><span id="tbl-cnt">0 rows</span></h2>
    <div class="filter-bar">
      <label>Source
        <select id="source-filter" onchange="onFilterChange()">
          <option value="__ALL__">All Sources</option>
        </select>
      </label>
      <label>Effort
        <select id="effort-filter" onchange="onFilterChange()">
          <option value="__ALL__">All Efforts</option>
          <option value="75">e=75 (Native High)</option>
          <option value="50">e=50 (Legacy)</option>
          <option value="Dir">Direct (No Think)</option>
        </select>
      </label>
      <label>Search
        <input id="search-filter" type="text" placeholder="Filter ID, source, probes..." oninput="onFilterChange()" style="min-width:210px;">
      </label>
      <button id="reset-filters" onclick="resetFilters()" style="display:none;">Reset Filters</button>
      <span id="filter-summary" style="font-size:11px;color:var(--cyan);margin-left:auto;"></span>
    </div>
    <div style="overflow-x:auto;max-height:440px;overflow-y:auto;">
      <table>
        <thead>
          <tr>
            <th style="cursor:pointer;" onclick="setSort('newest')">Question ID <span id="s-newest"></span></th>
            <th style="cursor:pointer;" onclick="setSort('source')">Source <span id="s-source"></span></th>
            <th>Effort</th>
            <th class="num" style="cursor:pointer;color:#f59e0b;" onclick="setSort('err_rate')">Error % <span id="s-err_rate"></span></th>
            <th class="num" style="cursor:pointer;" onclick="setSort('rollouts')">Valid m / N <span id="s-rollouts"></span></th>
            <th class="num" style="cursor:pointer;" onclick="setSort('win_tok')">Winner L_(1) <span id="s-win_tok"></span></th>
            <th class="num" style="cursor:pointer;" onclick="setSort('med_tok')">Median <span id="s-med_tok"></span></th>
            <th class="num" style="cursor:pointer;" onclick="setSort('iqr_tok')">IQR <span id="s-iqr_tok"></span></th>
            <th class="num" style="cursor:pointer;" onclick="setSort('cut')">Compression <span id="s-cut"></span></th>
            <th class="num" style="cursor:pointer;" onclick="setSort('est_q')">E[q] <span id="s-est_q"></span></th>
            <th>Probes</th>
          </tr>
        </thead>
        <tbody id="tbody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
let selectedId = null;
let lastData = null;
let sortKey = "newest";
let sortDir = -1; // -1 = desc, +1 = asc
let waveMode = "ac5"; // "ac5" | "v3" | "all"
let sourceFilter = "__ALL__";
let effortFilter = "__ALL__";
let searchFilter = "";

const AGENTIC_SOURCES = new Set(["v3_dsh_agent", "v3_hermes_agent", "v3_multifile_repo_agent", "ac5_t2_b2"]);

function setWave(w) {
  waveMode = w;
  selectedId = null;
  sourceFilter = "__ALL__";
  for (const id of ["ac5", "v3", "all"]) {
    const b = document.getElementById("wbtn-" + id);
    if (b) b.classList.toggle("active", id === w);
  }
  if (lastData) render(lastData);
}

function onFilterChange() {
  const sf = document.getElementById("source-filter");
  const ef = document.getElementById("effort-filter");
  const qf = document.getElementById("search-filter");
  if (sf) sourceFilter = sf.value;
  if (ef) effortFilter = ef.value;
  if (qf) searchFilter = (qf.value || "").trim().toLowerCase();
  if (lastData) render(lastData);
}

function resetFilters() {
  sourceFilter = "__ALL__";
  effortFilter = "__ALL__";
  searchFilter = "";
  const sf = document.getElementById("source-filter");
  const ef = document.getElementById("effort-filter");
  const qf = document.getElementById("search-filter");
  if (sf) sf.value = "__ALL__";
  if (ef) ef.value = "__ALL__";
  if (qf) qf.value = "";
  if (lastData) render(lastData);
}

function syncSourceDropdown(items) {
  const sf = document.getElementById("source-filter");
  if (!sf) return;
  const counts = {};
  let agenticCount = 0;
  for (const it of items) {
    const s = it.source || "unknown";
    counts[s] = (counts[s] || 0) + 1;
    if (AGENTIC_SOURCES.has(s)) agenticCount++;
  }
  const sources = Object.keys(counts).sort();
  const sig = items.length + "|" + sources.map(s => s + ":" + counts[s]).join(",");
  if (sf.dataset.sig === sig) {
    if (sf.value !== sourceFilter) sf.value = sourceFilter;
    return;
  }
  sf.dataset.sig = sig;
  let opts = `<option value="__ALL__">All Sources (${items.length})</option>`;
  if (agenticCount > 0) {
    opts += `<option value="__AGENTIC__">★ All Agentic: DSH + Hermes + Repo (${agenticCount})</option>`;
  }
  for (const s of sources) {
    const lbl = s.replace(/^v3_/, "");
    opts += `<option value="${s}">${lbl} (${counts[s]})</option>`;
  }
  sf.innerHTML = opts;
  if (sourceFilter !== "__ALL__" && sourceFilter !== "__AGENTIC__" && !counts[sourceFilter]) {
    sourceFilter = "__ALL__";
  }
  sf.value = sourceFilter;
}

function getWaveItems(items) {
  if (waveMode === "all") return items;
  return items.filter(it => (it.wave || "v3") === waveMode);
}

function getFilteredItems(items) {
  return getWaveItems(items).filter(it => {
    if (sourceFilter === "__AGENTIC__") {
      if (!AGENTIC_SOURCES.has(it.source)) return false;
    } else if (sourceFilter !== "__ALL__" && it.source !== sourceFilter) {
      return false;
    }
    if (effortFilter !== "__ALL__" && String(it.effort) !== effortFilter) {
      return false;
    }
    if (searchFilter) {
      const hay = `${it.id} ${it.source} ${it.probes || ""} ${it.track || ""}`.toLowerCase();
      if (!hay.includes(searchFilter)) return false;
    }
    return true;
  });
}

function setSort(k) {
  if (sortKey === k) {
    sortDir = -sortDir;
  } else {
    sortKey = k;
    sortDir = (k === "source") ? 1 : -1;
  }
  if (lastData) render(lastData);
}

function drawHistogram(item) {
  const svg = document.getElementById("hist-svg");
  if (!item || !item.valid_toks || !item.valid_toks.length) {
    svg.innerHTML = `<text x="300" y="125" fill="#6e7f99" text-anchor="middle" font-size="12">Waiting for valid passing rollouts...</text>`;
    return;
  }
  const vals = [...item.valid_toks].sort((a,b) => a - b);
  const minV = vals[0], maxV = Math.max(vals[vals.length - 1], minV + 100);
  const medV = item.med_tok || vals[Math.floor(vals.length / 2)];
  const winV = item.win_tok || minV;
  const W = 600, H = 245, pl = 42, pr = 20, pt = 28, pb = 38;
  const pw = W - pl - pr, ph = H - pt - pb;

  const nBins = Math.min(14, Math.max(6, Math.ceil(Math.sqrt(vals.length) * 1.6)));
  const lo = Math.max(0, Math.floor(minV * 0.88 / 50) * 50);
  const hi = Math.ceil(maxV * 1.06 / 50) * 50;
  const span = Math.max(100, hi - lo);
  const binW = span / nBins;
  const counts = new Array(nBins).fill(0);
  for (const v of vals) {
    const bi = Math.min(nBins - 1, Math.max(0, Math.floor((v - lo) / binW)));
    counts[bi]++;
  }
  const maxC = Math.max(1, ...counts);
  const xOf = v => pl + ((v - lo) / span) * pw;
  const yOf = c => pt + ph - (c / maxC) * ph;

  let out = "";
  for (let i = 0; i <= 4; i++) {
    const yy = pt + (ph * i / 4);
    const cv = Math.round(maxC * (4 - i) / 4);
    out += `<line x1="${pl}" y1="${yy}" x2="${W-pr}" y2="${yy}" stroke="#1f293d" stroke-dasharray="3,3"/>`;
    out += `<text x="${pl-6}" y="${yy+4}" fill="#8b9bb4" font-size="10" text-anchor="end">${cv}</text>`;
  }
  for (let b = 0; b < nBins; b++) {
    const bx = pl + (b / nBins) * pw + 1.5;
    const bw = (pw / nBins) - 3;
    const by = yOf(counts[b]);
    const bh = (pt + ph) - by;
    const binLo = lo + b * binW, binHi = binLo + binW;
    const isWinBin = winV >= binLo && winV <= binHi + 1;
    const col = isWinBin ? "#3fb950" : "#58a6ff";
    out += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${Math.max(2, bw).toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${col}" fill-opacity="0.78">
      <title>${Math.round(binLo)}–${Math.round(binHi)} tok: ${counts[b]} valid pass(es)</title></rect>`;
  }
  // X-axis ticks
  for (let i = 0; i <= 4; i++) {
    const tv = Math.round(lo + (span * i / 4));
    const xx = xOf(tv);
    out += `<text x="${xx}" y="${H-pb+14}" fill="#8b9bb4" font-size="10" text-anchor="middle">${tv}t</text>`;
  }
  // Winner & Median vertical lines
  const wx = xOf(winV), mx = xOf(medV);
  out += `<line x1="${mx}" y1="${pt-4}" x2="${mx}" y2="${pt+ph}" stroke="#d29922" stroke-width="2" stroke-dasharray="4,3"/>`;
  out += `<text x="${Math.min(W-48, mx+4)}" y="${pt+9}" fill="#d29922" font-size="10.5" font-weight="700">Med ${medV}t</text>`;
  out += `<line x1="${wx}" y1="${pt-6}" x2="${wx}" y2="${pt+ph}" stroke="#3fb950" stroke-width="2.2"/>`;
  out += `<text x="${Math.max(pl+4, wx+4)}" y="${pt-8}" fill="#3fb950" font-size="10.5" font-weight="800">Winner ${winV}t</text>`;
  let xFoot = `Valid Passing Completion Tokens (n=${vals.length} independent passes)`;
  if (item.is_summary_toks) {
    xFoot = `Summary quantiles [min, median, max] shown (m=${item.m_valid} valid passes; full array recorded on subsequent rows)`;
  } else if (item.wave === "ac5") {
    xFoot = `Valid Passing Completion Tokens (n=${vals.length} independent AC-5 T=2 passes · temp=${item.temp || 0.72}, effort=75)`;
  } else if (item.is_inflight) {
    xFoot = `Live Partial Passing Tokens So Far (n=${vals.length} / ${item.m_target || 16} target passes · AC-5 T=2, effort=75)`;
  }
  out += `<text x="${pl+pw/2}" y="${H-4}" fill="#8b9bb4" font-size="10.2" text-anchor="middle">${xFoot}</text>`;
  svg.innerHTML = out;
}

function drawScatter(items) {
  const svg = document.getElementById("scat-svg");
  if (!items.length) {
    svg.innerHTML = `<text x="270" y="125" fill="#6e7f99" text-anchor="middle" font-size="12">Waiting for first completed question...</text>`;
    return;
  }
  const W = 540, H = 245, pl = 48, pr = 18, pt = 18, pb = 36;
  const pw = W - pl - pr, ph = H - pt - pb;
  const maxT = Math.max(1500, ...items.map(i => Math.max(i.med_tok, i.win_tok))) * 1.08;
  const xOf = v => pl + (v / maxT) * pw;
  const yOf = v => pt + ph - (v / maxT) * ph;
  const eCol = {15: "#39c5cf", 25: "#3fb950", 50: "#58a6ff", 75: "#bc8cff"};

  let out = "";
  out += `<line x1="${xOf(0)}" y1="${yOf(0)}" x2="${xOf(maxT)}" y2="${yOf(maxT)}" stroke="#334155" stroke-dasharray="4,4"/>`;
  out += `<text x="${xOf(maxT*0.86)}" y="${yOf(maxT*0.91)}" fill="#64748b" font-size="9">0% cut (y=x)</text>`;
  out += `<line x1="${xOf(0)}" y1="${yOf(0)}" x2="${xOf(maxT)}" y2="${yOf(maxT*0.5)}" stroke="#238636" stroke-opacity="0.7" stroke-dasharray="4,3"/>`;
  out += `<text x="${xOf(maxT*0.82)}" y="${yOf(maxT*0.44)}" fill="#3fb950" font-size="9" font-weight="700">-50% cut</text>`;
  // Effort color legend
  const leg = [[15,"#39c5cf"],[25,"#3fb950"],[50,"#58a6ff"],[75,"#bc8cff"]];
  leg.forEach(([ef, col], idx) => {
    const lx = pl + 8 + idx * 54;
    out += `<circle cx="${lx}" cy="${pt+6}" r="3.6" fill="${col}"/><text x="${lx+7}" y="${pt+9}" fill="#8b9bb4" font-size="9.5">e=${ef}</text>`;
  });
  for (let i = 0; i <= 4; i++) {
    const tv = Math.round(maxT * i / 4);
    out += `<line x1="${pl}" y1="${yOf(tv)}" x2="${W-pr}" y2="${yOf(tv)}" stroke="#1b2436" stroke-dasharray="2,3"/>`;
    out += `<text x="${pl-6}" y="${yOf(tv)+3}" fill="#8b9bb4" font-size="9.5" text-anchor="end">${tv}</text>`;
    out += `<text x="${xOf(tv)}" y="${H-pb+14}" fill="#8b9bb4" font-size="9.5" text-anchor="middle">${tv}</text>`;
  }
  out += `<text x="${pl+pw/2}" y="${H-4}" fill="#8b9bb4" font-size="10" text-anchor="middle">Empirical Median Length (tok)</text>`;
  for (const it of items) {
    const col = eCol[it.effort] || "#58a6ff";
    const isSel = selectedId === it.id;
    out += `<circle cx="${xOf(it.med_tok).toFixed(1)}" cy="${yOf(it.win_tok).toFixed(1)}" r="${isSel ? 6.2 : 4.5}" fill="${col}" fill-opacity="0.88" stroke="${isSel ? '#ffffff' : '#0b0e14'}" stroke-width="${isSel ? 1.8 : 0.9}" style="cursor:pointer;" onclick="selectItem('${it.id}')">
      <title>${it.id} (e=${it.effort})&#10;Median: ${it.med_tok}t -> Winner: ${it.win_tok}t (-${Math.round((1-it.compression)*100)}% cut, m=${it.m_valid}/${it.rollouts})</title></circle>`;
  }
  svg.innerHTML = out;
}

function drawCompDist(items) {
  const svg = document.getElementById("comp-svg");
  const sub = document.getElementById("comp-sub");
  const valid = items.filter(it => (it.valid_toks || []).length >= 2);
  if (!valid.length) {
    svg.innerHTML = `<text x="270" y="64" fill="#6e7f99" text-anchor="middle" font-size="11">Waiting for multi-rollout questions...</text>`;
    sub.textContent = "";
    return;
  }
  const cuts = valid.map(it => Math.max(0, Math.min(90, (1 - it.compression) * 100)));
  const sorted = [...cuts].sort((a,b) => a - b);
  const med = sorted[Math.floor(sorted.length / 2)];
  const p75 = sorted[Math.floor(sorted.length * 0.75)];
  sub.textContent = `Med -${med.toFixed(0)}% · P75 -${p75.toFixed(0)}% (n=${valid.length})`;
  const W = 540, H = 120, pl = 34, pr = 14, pt = 14, pb = 24;
  const pw = W - pl - pr, ph = H - pt - pb;
  const nBins = 9; // 0-10, 10-20, ..., 80-90%
  const counts = new Array(nBins).fill(0);
  for (const c of cuts) counts[Math.min(nBins - 1, Math.floor(c / 10))]++;
  const maxC = Math.max(1, ...counts);
  let out = "";
  for (let b = 0; b < nBins; b++) {
    const bx = pl + (b / nBins) * pw + 2;
    const bw = (pw / nBins) - 4;
    const bh = (counts[b] / maxC) * ph;
    const by = pt + ph - bh;
    const col = b >= 5 ? "#3fb950" : (b >= 3 ? "#39c5cf" : "#58a6ff");
    out += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${col}" fill-opacity="0.82"><title>-${b*10}% to -${(b+1)*10}% cut: ${counts[b]} problem(s)</title></rect>`;
    if (counts[b] > 0) out += `<text x="${(bx+bw/2).toFixed(1)}" y="${(by-3).toFixed(1)}" fill="#cbd5e1" font-size="9" text-anchor="middle">${counts[b]}</text>`;
    out += `<text x="${(bx+bw/2).toFixed(1)}" y="${H-8}" fill="#8b9bb4" font-size="9" text-anchor="middle">-${b*10}%</text>`;
  }
  svg.innerHTML = out;
}

function render(d) {
  lastData = d;
  const ac5 = d.ac5 || {};
  const md = d.macdaddy || {};
  const r1 = md.ring1 || {}, r2 = md.ring2 || {};
  const isAc5View = (waveMode === "ac5");
  const isRetPhase = (!isAc5View && d.phase === "stock_thinking_ret" && d.kept === 0);

  const polStr = String(ac5.policy || "");
  const polShort = polStr.includes("7.1") ? "AC-7.1 c81" : (polStr.includes("candidate-6") ? "AC-6" : "AC-5");
  document.getElementById("wbtn-ac5").textContent = `Wave 2 (${polShort}): ${ac5.all_wave2_sft ?? ac5.kept ?? 0} SFT (Live W2I ${ac5.kept ?? 0}/${ac5.total_tasks ?? 26})`;
  document.getElementById("wbtn-v3").textContent = `Wave 1 Archive: Stock T=1 (${ac5.v3_archive_sft ?? 722})`;

  document.getElementById("md-rings").textContent =
    `Ring 1 (:18091) ${r1.running ?? 0}/16 run (${r1.waiting ?? 0} wait · ${r1.kv_pct ?? 0}% KV)  |  Ring 2 (:18092) ${r2.running ?? 0}/16 run (${r2.waiting ?? 0} wait · ${r2.kv_pct ?? 0}% KV · ${((r2.gen_tok||0)/1000).toFixed(0)}k gen tok)`;

  if (isAc5View) {
    const inf1 = (ac5.inflight_by_ring || {})["18091"] ?? 0;
    const inf2 = (ac5.inflight_by_ring || {})["18092"] ?? 0;
    const ext1 = (ac5.external_est_by_ring || {})["18091"] ?? Math.max(0, (r1.running ?? 0) - inf1);
    const ext2 = (ac5.external_est_by_ring || {})["18092"] ?? Math.max(0, (r2.running ?? 0) - inf2);
    const spr = ac5.slots_per_ring ?? 14;
    const totBud = ac5.total_slot_budget ?? (spr * 2);

    document.getElementById("hdr-title").textContent = `DS4.1 On-Policy T=2 (${polShort}) Anti-Benchmax & SPR Data-Gen Studio`;
    document.getElementById("hdr-sub").textContent =
      `Policy: ${ac5.policy || "AC-7.1 + c81"} · Dual-Ring ${totBud}/32 Seats (≤14/16/ring Instant StarGate Yield) · Wave 2I 3D/O(3)/SPR (m=${ac5.m_target || 5})`;
    document.getElementById("phase-txt").textContent =
      `${ac5.phase || "running"} · R1=${inf1}/${spr} + R2=${inf2}/${spr} (${inf1 + inf2}/${totBud} slots, m=${ac5.m_target || 5})`;

    document.getElementById("kl-kept").textContent = ac5.is_w2i ? `Wave 2I (${polShort}) Live` : `Wave 2 (${polShort}) Certified`;
    document.getElementById("k-kept").textContent = `${ac5.kept ?? 0} / ${ac5.total_tasks ?? 26}`;
    document.getElementById("k-ret").textContent =
      `Processed: ${ac5.processed ?? 0}/${ac5.total_tasks ?? 26} · Skip: ${ac5.skipped ?? 0} · W2I DPO: ${ac5.dpo_total ?? 0} (All W2: ${ac5.all_wave2_sft ?? 0} SFT / ${ac5.all_wave2_dpo ?? 0} DPO)`;

    document.getElementById("k-eta").textContent =
      ac5.eta_hr !== null && ac5.eta_hr !== undefined ? `~${ac5.eta_hr}h left` : (ac5.phase === "complete" ? "Done" : "Estimating...");
    document.getElementById("k-rate").textContent = `${ac5.rate_per_hr ?? 0} tasks/hr · ${ac5.elapsed_min ?? 0}m elapsed`;

    document.getElementById("k-comp").textContent = ac5.kept ? `-${ac5.avg_compression_pct}%` : "—";
    document.getElementById("k-toks").textContent = ac5.kept
      ? `Avg Win ${ac5.avg_win_tok}t vs Med ${ac5.avg_med_tok}t`
      : `Waiting for next ${polShort} winner...`;

    document.getElementById("k-m").textContent = ac5.kept ? `${ac5.avg_m} / ${ac5.m_target ?? 5}` : `— / ${ac5.m_target ?? 5}`;
    const eqAc5 = ac5.avg_m > 0 ? (100 / (ac5.avg_m + 1)).toFixed(1) : "16.7";
    document.getElementById("k-q").textContent = `Avg E[quantile] ≈ ${eqAc5}% (strict e=75, 0 MCQs)`;

    document.getElementById("kl-eff").textContent = "Dual-Ring Load & StarGate Guard";
    document.getElementById("k-eff").textContent = `R1: ${inf1}/${spr} · R2: ${inf2}/${spr}`;
    document.getElementById("k-drop").textContent =
      `StarGate ext: R1=${ext1}, R2=${ext2} (instant yield to 0 on ext≥1)`;

    const pctAc5 = Math.min(100, Math.round(((ac5.processed ?? 0) / Math.max(1, ac5.total_tasks ?? 26)) * 100));
    document.getElementById("p-title").textContent = ac5.is_w2i
      ? `Live Wave 2I (${polShort} · 3D Spatial / O(3) Symmetry / Nonlinear / SPR Repos) Progress`
      : `Overall Wave 2 (${polShort} T=2) Clean-Room Progress`;
    document.getElementById("p-pct").textContent =
      `Wave 2I (${polShort}): ${pctAc5}% (${ac5.processed ?? 0}/${ac5.total_tasks ?? 26} tasks · ${ac5.kept ?? 0} winners, ${ac5.skipped ?? 0} gated, ${ac5.dpo_total ?? 0} DPO)`;
    document.getElementById("p-bar").style.width = pctAc5 + "%";

    document.getElementById("md-title").textContent =
      `Wave 2A→2I (${polShort}) Clean-Room Frontier Buckets (0 Benchmark 13-Gram Overlap · 0 MCQs · Effort=75 Strict)`;
    document.getElementById("md-kpis").innerHTML = `
      <div class="kpi"><div class="k">Wave 2I · 3D/O(3) &amp; SPR (Live)</div><div class="v" style="color:var(--green);">${ac5.w2i_kept ?? 0} / 26</div><div class="s">${ac5.w2i_skip ?? 0} skip · ${ac5.w2i_dpo ?? 0} SPR/3D DPO</div></div>
      <div class="kpi"><div class="k">Waves 2C–2H · Protocol/Frontier</div><div class="v" style="color:var(--accent);">${ac5.w2cdegh_kept ?? 0}</div><div class="s">Protocol + Firecrawl + Frontier · ${ac5.w2cdegh_dpo ?? 0} DPO</div></div>
      <div class="kpi"><div class="k">Waves 2A–2B · Code &amp; Science</div><div class="v" style="color:var(--purple);">${(ac5.b1_kept ?? 0) + (ac5.b2_kept ?? 0) + (ac5.b3_kept ?? 0)}</div><div class="s">AtCoder + &lt;DSML&gt; Repos + Science</div></div>
      <div class="kpi"><div class="k">Total Wave 2A–2I On-Policy Bank</div><div class="v" style="color:var(--cyan);">${ac5.all_wave2_sft ?? 0} SFT</div><div class="s"><b>${ac5.all_wave2_dpo ?? 0}</b> verified Wave-2 DPO pairs</div></div>
      <div class="kpi"><div class="k">Wave 1 Stock T=1 Archive</div><div class="v" style="color:var(--muted);">${ac5.v3_archive_sft ?? 722}</div><div class="s">${ac5.v3_archive_dpo ?? 653} archive DPO (switch wave above)</div></div>
    `;
  } else {
    document.getElementById("hdr-title").textContent = waveMode === "all"
      ? "DS4.1 Combined Waves (v3 Stock T=1 + v4 AC-5 T=2) Data-Gen Studio"
      : "Wave 1 Archive · v3 Pure Stock T=1 Order-Statistics Studio";
    document.getElementById("hdr-sub").textContent =
      "Completed Wave 1 Stock T=1 Archive (500 C/C++/Rust/LC + 50 DSH/Hermes + 44 CF + 24 Repo + 80 Direct + 653 DPO)";
    document.getElementById("phase-txt").textContent = `archive complete · Wave 1 Stock T=1 (m=20)`;

    document.getElementById("kl-kept").textContent = "Wave 1 Certified Kept";
    document.getElementById("k-kept").textContent = `${d.kept} / ${d.target_kept}`;
    document.getElementById("k-ret").textContent = `Stock Thinking Ret: ${d.ret_kept} / ${d.ret_target}`;
    document.getElementById("k-eta").textContent = "Archive Done";
    document.getElementById("k-rate").textContent = `${ac5.v3_archive_sft ?? 722} total Wave-1 SFT rows`;
    document.getElementById("k-comp").textContent = d.kept ? `-${d.avg_compression_pct}%` : "—";
    document.getElementById("k-toks").textContent = `Avg Win ${d.avg_win_tok}t vs Med ${d.avg_med_tok}t`;
    document.getElementById("k-m").textContent = `${d.avg_m} / 20`;
    const eq = d.avg_m > 0 ? (100 / (d.avg_m + 1)).toFixed(1) : "4.8";
    document.getElementById("k-q").textContent = `Avg E[quantile] ≈ ${eq}% (cap ≤${d.max_keep_tokens}t)`;
    document.getElementById("kl-eff").textContent = "Effort Mix";
    const effSrc = d.eff_counts || {};
    document.getElementById("k-eff").textContent = [15,25,50,75].map(e => `e${e}:${effSrc[String(e)]||0}`).join(" · ");
    document.getElementById("k-drop").textContent = `Fail: ${d.failed} · Easy Slop Dropped: ${d.easy_slop}`;

    document.getElementById("p-title").textContent = "Wave 1 Archive Progress";
    document.getElementById("p-pct").textContent = `Wave 1 (Stock T=1 Order-Stats): 100% (${d.kept}/${d.target_kept})`;
    document.getElementById("p-bar").style.width = "100%";

    document.getElementById("md-title").textContent = "Wave 1 Archive · Stock T=1 Pipelines";
    document.getElementById("md-kpis").innerHTML = `
      <div class="kpi"><div class="k">Ring 1 · C11/C++20/Rust/TS/LC</div><div class="v" style="color:var(--accent);">${d.kept} / ${d.target_kept}</div><div class="s">Wilks m=20 · pure e=75 · conc=10/16</div></div>
      <div class="kpi"><div class="k">Ring 2 · DSH + Hermes Agents</div><div class="v" style="color:var(--green);">${md.dsh_hermes_kept ?? 0} / ${md.dsh_hermes_target ?? 52}</div><div class="s">Wilks m=12 · 0 err · ${md.dsh_hermes_dpo ?? 0} DPO</div></div>
      <div class="kpi"><div class="k">Ring 2 · Codeforces stdin/stdout</div><div class="v" style="color:var(--purple);">${md.cf_kept ?? 0} / ${md.cf_target ?? 80}</div><div class="s">Wilks+ m=10 · ${md.cf_dpo ?? 0} DPO</div></div>
      <div class="kpi"><div class="k">Ring 2 · Multi-File Repo Agents</div><div class="v" style="color:var(--green);">${md.repo_kept ?? 0} / ${md.repo_target ?? 24}</div><div class="s">DONE · 0 tool err · 0 Agentic19 overlap</div></div>
      <div class="kpi"><div class="k">Direct Multi-Hop &amp; Total DPO</div><div class="v" style="color:var(--cyan);">${(md.hdmh_kept ?? 0) + (md.odmh_kept ?? 0)} / 80</div><div class="s">Total DPO pairs: <b>${md.dpo_total ?? 0}</b></div></div>
    `;
  }

  const ifEntries = Object.entries(d.in_flight || {});
  document.getElementById("if-cnt").textContent = `${ifEntries.length} active`;
  document.getElementById("inflight-box").innerHTML = ifEntries.length ? ifEntries.map(([id, st]) => {
    const toks = st.valid_toks || [];
    const best = toks.length ? ` · min ${toks[0]}t` : "";
    const ipct = Math.min(100, Math.round((st.m / Math.max(1, st.m_target)) * 100));
    return `
    <div class="if-box" style="${selectedId === id ? 'border-color:var(--accent);background:#1b2538;' : ''}" onclick="selectItem('${id}')">
      <div class="if-id">${id}</div>
      <div class="if-sub"><span class="badge e${st.effort}">e=${st.effort}</span> ${st.phase} · <b>m=${st.m}/${st.m_target}</b> (N=${st.rollouts})${best} · ${st.kind}</div>
      <div class="prog-wrap" style="height:5px;margin-top:6px;"><div class="prog-bar" style="width:${ipct}%;"></div></div>
    </div>`;
  }).join("") : `<div style="color:var(--muted);font-size:12px;">No active problems in flight.</div>`;

  syncSourceDropdown(getWaveItems(d.items));
  const filteredItems = getFilteredItems(d.items);
  const isFiltered = (sourceFilter !== "__ALL__" || effortFilter !== "__ALL__" || searchFilter !== "");
  const resetBtn = document.getElementById("reset-filters");
  if (resetBtn) resetBtn.style.display = isFiltered ? "inline-block" : "none";
  const fsum = document.getElementById("filter-summary");
  if (fsum) {
    if (isFiltered && filteredItems.length) {
      const avgWin = Math.round(filteredItems.reduce((a, b) => a + (b.win_tok || 0), 0) / filteredItems.length);
      const avgMed = Math.round(filteredItems.reduce((a, b) => a + (b.med_tok || 0), 0) / filteredItems.length);
      const cutPct = avgMed > 0 ? Math.round((1 - avgWin / avgMed) * 100) : 0;
      fsum.textContent = `Filtered slice: ${filteredItems.length} rows · Avg Win ${avgWin}t vs Med ${avgMed}t (-${cutPct}%)`;
    } else if (isFiltered) {
      fsum.textContent = `No rows match current filter`;
    } else {
      fsum.textContent = "";
    }
  }

  if (isRetPhase && (d.ret_items || []).length) {
    document.getElementById("tbl-cnt").textContent = `${d.ret_kept} / ${d.ret_target} retention rows (Phase 1)`;
    document.getElementById("tbody").innerHTML = d.ret_items.map(r => `
      <tr class="row">
        <td><code>${r.id}</code></td>
        <td>stock_thinking_ret</td>
        <td><span class="badge e${r.effort}">e=${r.effort}</span></td>
        <td>retention</td>
        <td class="num">1 / 1</td>
        <td class="num" style="color:var(--accent);font-weight:700;">${r.tok}t</td>
        <td class="num">—</td><td class="num">—</td><td class="num">—</td><td class="num">—</td>
        <td style="color:var(--muted);font-size:11px;max-width:340px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${(r.prompt_preview || "").replace(/</g, "&lt;")}</td>
      </tr>
    `).join("");
  } else {
    const keys = ["newest","source","err_rate","rollouts","win_tok","med_tok","iqr_tok","cut","est_q"];
    for (const k of keys) {
      const el = document.getElementById("s-" + k);
      if (el) el.textContent = (sortKey === k) ? (sortDir < 0 ? "▼" : "▲") : "";
    }
    const enriched = filteredItems.map((it, idx) => ({
      ...it,
      _idx: idx,
      err_rate: Math.max(0, 1 - (it.m_valid / Math.max(1, it.rollouts))),
      cut: 1 - it.compression,
    }));
    enriched.sort((a, b) => {
      if (sortKey === "newest") return sortDir < 0 ? (a._idx - b._idx) : (b._idx - a._idx);
      if (sortKey === "source") return sortDir * a.source.localeCompare(b.source);
      return sortDir * ((a[sortKey] ?? 0) - (b[sortKey] ?? 0));
    });
    const waveItems = getWaveItems(d.items);
    document.getElementById("tbl-cnt").textContent = isFiltered
      ? `${filteredItems.length} / ${waveItems.length} certified (filtered)`
      : `${waveItems.length} certified (${waveMode === "ac5" ? "Wave 2 AC-5 T=2" : (waveMode === "v3" ? "Wave 1 Archive" : "All Waves")})`;
    document.getElementById("tbody").innerHTML = enriched.map(it => {
      const errPct = Math.round(it.err_rate * 100);
      const errCol = errPct >= 50 ? "#f85149" : (errPct >= 20 ? "#d29922" : "var(--muted)");
      const effLabel = it.effort === "Dir" ? "Dir" : `e=${it.effort}`;
      return `
      <tr class="row ${selectedId === it.id ? "sel" : ""}" onclick="selectItem('${it.id}')">
        <td><code>${it.id}</code></td>
        <td>${it.source.replace(/^v3_/, "")}</td>
        <td><span class="badge e${it.effort}">${effLabel}</span></td>
        <td class="num" style="color:${errCol};font-weight:700;">${errPct}%</td>
        <td class="num">${it.m_valid} / ${it.rollouts}</td>
        <td class="num" style="color:var(--green);font-weight:700;">${it.win_tok}t</td>
        <td class="num">${it.med_tok}t</td>
        <td class="num">${it.iqr_tok}t</td>
        <td class="num" style="color:var(--cyan);font-weight:700;">${it.cut >= 0 ? "-" : "+"}${Math.abs(Math.round(it.cut * 100))}%</td>
        <td class="num">${(it.est_q * 100).toFixed(1)}%</td>
        <td style="color:var(--muted);font-size:11px;">${it.probes}</td>
      </tr>`;
    }).join("");
  }

  drawScatter(filteredItems);
  drawCompDist(filteredItems);

  let chosen = null;
  if (selectedId) {
    chosen = filteredItems.find(x => x.id === selectedId) || d.items.find(x => x.id === selectedId);
    if (!chosen && d.in_flight && d.in_flight[selectedId]) {
      const inf = d.in_flight[selectedId];
      const ivt = [...(inf.valid_toks || [])].sort((a,b) => a - b);
      chosen = {id: selectedId, effort: inf.effort, m_valid: inf.m, m_target: inf.m_target, is_inflight: true, valid_toks: ivt, win_tok: ivt[0], prompt_preview: `Live in-flight: ${inf.phase} (m=${inf.m}/${inf.m_target}, rollouts=${inf.rollouts})`};
    }
  }
  if (!chosen && filteredItems.length) chosen = filteredItems[0];
  if (!chosen && !isRetPhase && ifEntries.length) {
    const sortedInf = [...ifEntries].sort((a,b) => (b[1].valid_toks||[]).length - (a[1].valid_toks||[]).length);
    const [topId, inf] = sortedInf[0];
    const vt = [...(inf.valid_toks || [])].sort((a,b) => a - b);
    chosen = {id: topId, effort: inf.effort, m_valid: inf.m, m_target: inf.m_target, is_inflight: true, valid_toks: vt, win_tok: vt[0], prompt_preview: `Live in-flight: ${inf.phase} (m=${inf.m}/${inf.m_target}, rollouts=${inf.rollouts}) · Click any In-Flight card above to switch.`};
  }
  if (!chosen && isRetPhase && (d.ret_toks || []).length) {
    const sorted = [...d.ret_toks].sort((a,b) => a - b);
    chosen = {
      id: "Phase 1 · Stock Thinking Retention",
      effort: "50/75",
      m_valid: sorted.length,
      valid_toks: sorted,
      win_tok: sorted[0],
      med_tok: d.ret_med_tok,
      prompt_preview: `Live length distribution of ${sorted.length} / ${d.ret_target} pure Stock T=1 thinking retention traces (e=50 & e=75). Min: ${sorted[0]}t · Median: ${d.ret_med_tok}t · Max: ${sorted[sorted.length-1]}t.`
    };
  }
  if (chosen) {
    document.getElementById("hist-title").textContent = `Histogram · ${chosen.id} (e=${chosen.effort}, n=${chosen.m_valid})`;
    document.getElementById("hist-sub").textContent = chosen.compression ? `Winner ${chosen.win_tok}t vs Med ${chosen.med_tok}t (-${Math.round((1-chosen.compression)*100)}%)` : (isRetPhase ? `Live Phase 1 retention lengths` : "Live partial distribution");
    document.getElementById("prompt-preview").textContent = chosen.prompt_preview || "";
    drawHistogram(chosen);
  }
}

function selectItem(id) {
  selectedId = id;
  if (lastData) render(lastData);
}

async function poll() {
  try {
    const d = await fetch("/api/state").then(r => r.json());
    render(d);
  } catch (e) {}
}
poll();
setInterval(poll, 4500);
</script>
</body>
</html>
"""


def _cached_snapshot_bytes() -> tuple[bytes, bytes]:
    global _SNAPSHOT_CACHE
    now = time.monotonic()
    if (now - _SNAPSHOT_CACHE[0]) < 1.5 and _SNAPSHOT_CACHE[1]:
        return _SNAPSHOT_CACHE[1], _SNAPSHOT_CACHE[2]
    raw = json.dumps(_build_snapshot()).encode("utf-8")
    gz = gzip.compress(raw, compresslevel=5)
    _SNAPSHOT_CACHE = (now, raw, gz)
    return raw, gz


class DualStackServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class _IPv6LoopbackServer(ThreadingHTTPServer):
    address_family = socket.AF_INET6
    allow_reuse_address = True
    daemon_threads = True


class Handler(BaseHTTPRequestHandler):
    def address_string(self) -> str:
        return str(self.client_address[0])

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_bytes(self, raw: bytes, gz: bytes | None, ctype: str) -> None:
        ae = self.headers.get("Accept-Encoding", "")
        use_gz = gz is not None and "gzip" in ae
        payload = gz if use_gz else raw
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        if use_gz:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            raw = HTML.encode("utf-8")
            self._send_bytes(raw, gzip.compress(raw, compresslevel=5), "text/html; charset=utf-8")
            return
        if u.path == "/api/state":
            raw, gz = _cached_snapshot_bytes()
            self._send_bytes(raw, gz, "application/json; charset=utf-8")
            return
        self.send_error(404)


def main() -> None:
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    _cached_snapshot_bytes()  # pre-warm JSONL cache at startup
    try:
        srv6 = _IPv6LoopbackServer(("::1", PORT), Handler)
        threading.Thread(target=srv6.serve_forever, daemon=True).start()
    except Exception:
        pass
    srv = DualStackServer(("127.0.0.1", PORT), Handler)
    print(f"[v3_datagen_ui] Listening on http://127.0.0.1:{PORT}/ and http://localhost:{PORT}/ (mtime-cached + gzip)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
