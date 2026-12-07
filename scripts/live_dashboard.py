#!/usr/bin/env python3
"""Zero-dependency live Mission Control web UI for M3 Ultra Loop Training + Ring 1 v3 Trace Factory.

Serves http://127.0.0.1:8765/ (auto-refreshes every 5s directly from log.jsonl & v3_traces/live_status.json).
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import json
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RUNS_DIR = Path(str(_REPO_ROOT / "runs"))
V3_DIR = Path(str(_REPO_ROOT / "v3_traces"))
V3_STATUS = V3_DIR / "live_status.json"
V3_KEPT = V3_DIR / "v3_concise_traces.jsonl"
V3_DPO = V3_DIR / "v3_dpo_pairs.jsonl"
V3_RET = V3_DIR / "v3_stock_thinking_ret.jsonl"

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>DS4.1 Loop Adapter — Live Mission Control</title>
  <style>
    :root {
      --bg: #0b0e14; --card: #131822; --card2: #181f2c; --border: #232b3a;
      --fg: #e6edf3; --muted: #8b949e;
      --c1: #58a6ff; --c2: #bc8cff; --c3: #3fb950; --c4: #f472b6; --warn: #d29922; --err: #f85149;
      --tip-bg: rgba(13, 17, 23, 0.96);
    }
    @media (prefers-color-scheme: light) {
      :root {
        --bg: #f6f8fa; --card: #ffffff; --card2: #f0f4f8; --border: #d0d7de;
        --fg: #1f2328; --muted: #656d76;
        --c1: #0969da; --c2: #8250df; --c3: #1a7f37; --c4: #bf3989; --warn: #9a6700; --err: #cf222e;
        --tip-bg: rgba(255, 255, 255, 0.97);
      }
    }
    * { box-sizing: border-box; }
    body { margin: 0; padding: 20px; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif; background: var(--bg); color: var(--fg); }
    .wrap { max-width: 1160px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }
    .header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 12px; }
    h1 { margin: 0; font-size: 20px; font-weight: 700; letter-spacing: -0.02em; }
    .badge { font-size: 12px; padding: 3px 10px; border-radius: 999px; border: 1px solid var(--border); color: var(--c3); font-weight: 600; }
    .pill { display: inline-flex; align-items: center; gap: 4px; font-size: 11px; padding: 2px 8px; border-radius: 999px; font-weight: 600; }
    .pill-12 { background: rgba(88, 166, 255, 0.14); color: var(--c1); border: 1px solid rgba(88, 166, 255, 0.35); }
    .pill-48 { background: rgba(188, 140, 255, 0.14); color: var(--c2); border: 1px solid rgba(188, 140, 255, 0.35); }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr)); gap: 12px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }
    .k { font-size: 12px; color: var(--muted); margin-bottom: 4px; display: flex; align-items: center; gap: 6px; }
    .v { font-size: 21px; font-weight: 700; font-variant-numeric: tabular-nums; }
    .sub { font-size: 12px; color: var(--muted); margin-top: 3px; font-variant-numeric: tabular-nums; }
    .ok { color: var(--c3); } .p1 { color: var(--c1); } .p2 { color: var(--c2); } .warn { color: var(--warn); } .neg { color: var(--err); }
    .charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(490px, 1fr)); gap: 16px; }
    .chart-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; margin-bottom: 6px; }
    .chart-title { font-size: 14px; font-weight: 600; display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
    .chart-sub { font-size: 11.5px; color: var(--muted); margin-bottom: 8px; line-height: 1.4; }
    .toggle-group { display: inline-flex; background: var(--card2); border: 1px solid var(--border); border-radius: 8px; padding: 2px; gap: 2px; flex-shrink: 0; }
    .toggle-btn { font-size: 11px; font-weight: 600; padding: 4px 10px; border-radius: 6px; border: none; background: transparent; color: var(--muted); cursor: pointer; transition: all 0.15s ease; }
    .toggle-btn:hover { color: var(--fg); }
    .toggle-btn.active-12 { background: var(--c1); color: #fff; }
    .toggle-btn.active-48 { background: var(--c2); color: #fff; }
    .cohort-bar { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; padding: 10px 14px; background: var(--card); border: 1px solid var(--border); border-radius: 12px; }
    .cohort-bar-left { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; font-size: 13px; }
    svg { width: 100%; height: auto; display: block; cursor: crosshair; }
    .bar-bg { width: 100%; height: 8px; background: var(--border); border-radius: 999px; overflow: hidden; margin-top: 8px; }
    .bar-fill { height: 100%; background: linear-gradient(90deg, var(--c1), var(--c2)); transition: width 0.4s ease; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
    th, td { text-align: left; padding: 7px 9px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; }
    .muted { color: var(--muted); font-size: 12px; }
    .help-icon {
      display: inline-flex; align-items: center; justify-content: center;
      width: 16px; height: 16px; border-radius: 50%;
      border: 1px solid var(--border); background: var(--card2);
      color: var(--muted); font-size: 10.5px; font-weight: 700;
      cursor: help; flex-shrink: 0; user-select: none;
    }
    .help-icon:hover { border-color: var(--c1); color: var(--c1); }
    #tooltip {
      position: fixed; z-index: 9999; pointer-events: none; opacity: 0;
      transition: opacity 0.1s ease;
      background: var(--tip-bg); border: 1px solid var(--border);
      border-radius: 10px; padding: 10px 12px; max-width: 310px;
      box-shadow: 0 10px 28px rgba(0, 0, 0, 0.45);
      font-size: 12px; line-height: 1.45; color: var(--fg);
      backdrop-filter: blur(8px);
    }
    .tip-title { font-weight: 700; font-size: 12.5px; margin-bottom: 5px; display: flex; justify-content: space-between; gap: 12px; align-items: center; }
    .tip-row { display: flex; justify-content: space-between; align-items: center; gap: 14px; font-variant-numeric: tabular-nums; margin: 2px 0; }
    .tip-label { display: flex; align-items: center; gap: 6px; color: var(--muted); }
    .tip-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
    .tip-note { margin-top: 6px; padding-top: 6px; border-top: 1px solid var(--border); color: var(--muted); font-size: 11px; line-height: 1.4; }
    a { color: var(--c1); text-decoration: none; }
    a:hover { text-decoration: underline; }
    .chip-list { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
    .chip { font-size: 11px; padding: 3px 8px; border-radius: 6px; background: var(--card2); border: 1px solid var(--border); font-variant-numeric: tabular-nums; }
  </style>
</head>
<body>
<div id="tooltip"></div>
<div class="wrap">
  <div class="header">
    <div>
      <h1 id="run-title">DeepSeek-V4.1 Loop Adapter — Live Mission Control</h1>
      <div id="subtitle" class="muted">Loading live metrics...</div>
    </div>
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
      <select id="run-select" onchange="selectRun(this.value)" style="background:var(--card2);color:var(--fg);border:1px solid var(--border);border-radius:8px;padding:5px 10px;font-size:12px;font-weight:600;cursor:pointer;"></select>
      <span id="live-badge" class="badge">● LIVE · 5s refresh</span>
    </div>
  </div>

  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;">
      <strong id="prog-label">Training Progress</strong>
      <span id="eta-label" class="muted">—</span>
    </div>
    <div class="bar-bg"><div id="prog-bar" class="bar-fill" style="width:0%"></div></div>
  </div>

  <div class="grid" id="kpis"></div>

  <!-- Synced Validation Cohort Switcher -->
  <div class="cohort-bar">
    <div class="cohort-bar-left">
      <strong>Validation Charts Cohort</strong>
      <span class="help-icon" data-help-title="Why 12-row Probes and 48-row Full are kept separate" data-help-body="12-row Probes run between full validations as a fast pulse check on a fixed 12-row subset. 48-row Full is the authoritative held-out evaluation cohort. Keeping them separate avoids fake jumps between different subsets.">?</span>
      <span id="cohort-pill" class="pill pill-12">12-row Probes</span>
      <span id="cohort-desc" class="muted">Fast pulse · never mixed with 48-row checkpoints</span>
    </div>
    <div class="toggle-group">
      <button id="btn-12" class="toggle-btn active-12" onclick="setTestMode('12', true)">12-row Probes</button>
      <button id="btn-48" class="toggle-btn" onclick="setTestMode('48', true)">48-row Full</button>
    </div>
  </div>

  <div class="charts">
    <div class="card">
      <div class="chart-head">
        <div class="chart-title">
          <span>Held-Out Test Error vs Stock (Δ Val NLL · ↓ lower is better)</span>
          <span class="help-icon" data-help-title="Held-Out Test Error vs Stock (Δ Val NLL)" data-help-body="Change in cross-entropy error on unseen validation rows relative to Stock DeepSeek-V4.1 (0.000 dashed line). More negative = better predictions. Compare T=2/3/4 (loop ON) against Gates=0 (dashed yellow = LoRA adapter only, loop OFF). Hover any point for exact NLL & delta.">?</span>
        </div>
        <span id="badge-test" class="pill pill-12">12r</span>
      </div>
      <div class="chart-sub" id="sub-test">Hover chart for exact Step, raw NLL, and Δ vs Stock.</div>
      <svg id="svg-test" viewBox="0 0 540 245"></svg>
    </div>

    <div class="card">
      <div class="chart-head">
        <div class="chart-title">
          <span>Loop Error vs LoRA-Only (Δ NLL vs <code>Gates=0</code> · ↓ lower is better)</span>
          <span class="help-icon" data-help-title="Loop Error vs LoRA-Only (Gates=0)" data-help-body="Matches the left chart: LOWER (below 0) is BETTER! The dashed 0 line is your trained LoRA running 1 pass with the loop OFF (Gates=0). Any curve BELOW 0 means extra loop passes beat LoRA-only. T=2 State (dashed purple) isolates pure hidden-state thinking (below 0 = genuine state carry).">?</span>
        </div>
        <span id="badge-val" class="pill pill-12">12r</span>
      </div>
      <div class="chart-sub" id="sub-val">Dashed 0 = Gates=0 (LoRA only) · below 0 means looping beats LoRA-only.</div>
      <svg id="svg-val" viewBox="0 0 540 245"></svg>
    </div>

    <div class="card">
      <div class="chart-head">
        <div class="chart-title">
          <span>Training Error (Cross-Entropy NLL · ↓ lower is better)</span>
          <span class="help-icon" data-help-title="Training Cross-Entropy (CE NLL)" data-help-body="Batch prediction error on training examples. Raw batches jump around because some rows are easy and some are hard; watch the smooth blue 9-step moving average trending downward.">?</span>
        </div>
        <span class="muted">raw batch + 9-step MA</span>
      </div>
      <div class="chart-sub">Green vertical dashes mark held-out validation checks.</div>
      <svg id="svg-ce" viewBox="0 0 540 245"></svg>
    </div>

    <div class="card">
      <div class="chart-head">
        <div class="chart-title">
          <span>Entry Gates Opening (<code>gs_absmax</code> · ↑ volume knob)</span>
          <span class="help-icon" data-help-title="Pass Entry Gates (gs_absmax)" data-help-body="Max magnitude of the learned scalar valve feeding each recurrent pass back into the core (p1 = Pass 2, p2 = Pass 3). Starts at 0.0 (identity = exact Stock model) and opens smoothly as the loop learns to refine hidden states. Healthy range: 0.03 – 0.15.">?</span>
        </div>
        <span class="muted" id="gates-sub-tag">p1 (T=2) · p2 (T=3)</span>
      </div>
      <div class="chart-sub">Starts at 0.0 (exact Stock). Opens cleanly without sudden spikes.</div>
      <svg id="svg-gates" viewBox="0 0 540 245"></svg>
    </div>

    <div class="card">
      <div class="chart-head">
        <div class="chart-title">
          <span id="kl-title">KL Retention Anchor</span>
          <span class="help-icon" data-help-title="KL Anchor (Forgetting Shield)" data-help-body="Measures how far the adapted model's next-token probabilities drift from Stock DeepSeek-V4.1 on retention data. Staying low (~0.01 – 0.12) keeps the base model's general knowledge and coding instincts intact.">?</span>
        </div>
        <span class="muted">keeps base model intact</span>
      </div>
      <div class="chart-sub">Low steady KL means zero catastrophic forgetting.</div>
      <svg id="svg-kl" viewBox="0 0 540 245"></svg>
    </div>

    <div class="card">
      <div class="chart-head">
        <div class="chart-title">
          <span>Cohort Snapshot: <code>12-row Probes</code> vs <code>48-row Full</code></span>
          <span class="help-icon" data-help-title="Side-by-Side Cohort Snapshot" data-help-body="Shows the latest 12-row Probe and latest 48-row Full validation side-by-side so you can read both numbers clearly without ever blending them on the same graph.">?</span>
        </div>
        <span class="muted">latest numbers side-by-side</span>
      </div>
      <div id="ab-box" style="font-size:13px;line-height:1.55;"></div>
    </div>
  </div>

  <div class="card">
    <div class="chart-head">
      <div class="chart-title">
        <span id="val-hist-title">Validation History (<code>probe_val</code> every 25 steps · full 48-row <code>val</code> every 50)</span>
        <span class="help-icon" data-help-title="Reading the Validation Table" data-help-body="T=1 Stock is the frozen base model. Gates=0 is your LoRA adapter with loop valves clamped to 0. T=2/3 Gain = Gates=0 minus T=k (green positive = loop beating LoRA-only). Time shows PR #7's ~2x speedup in action!">?</span>
      </div>
      <span class="muted">PR #7 shared-chain val cuts time ~2×</span>
    </div>
    <div style="overflow-x:auto;">
      <table>
        <thead id="val-thead">
          <tr>
            <th>Step</th><th>Cohort</th><th>Time</th>
            <th>T=1 Stock</th><th>Gates=0</th><th>T=2</th><th>T=3</th>
            <th>T=2 Gain</th><th>T=2 State</th><th>T=3 Gain</th>
          </tr>
        </thead>
        <tbody id="val-table"></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <div class="chart-head">
      <div class="chart-title">
        <span>Ring 1 Wave 2 Trace &amp; DPO Factory (v3 · C11 / C++20 / Rust / TS / LC / Math)</span>
        <span class="help-icon" data-help-title="Ring 1 Wave 2 Data Factory" data-help-body="Runs directly on Ring 1 (2 StarGate slots free) generating execution-verified Wilks order-statistic traces (shortest passing out of m=20) plus paired DPO rejected traces.">?</span>
      </div>
      <span id="v3-meta" class="muted">—</span>
    </div>
    <div class="grid" id="v3-kpis"></div>
    <div id="v3-inflight" class="chip-list"></div>
  </div>
</div>

<script>
let testMode = null; // auto-pick '12' until 48r has >= 2 checkpoints, unless user manually clicks
let userPinnedMode = false;
const chartRegistry = {};

const tipEl = document.getElementById('tooltip');
function showTip(html, clientX, clientY) {
  tipEl.innerHTML = html;
  tipEl.style.opacity = '1';
  const pad = 14;
  const r = tipEl.getBoundingClientRect();
  let left = clientX + pad;
  let top = clientY + pad;
  if (left + r.width > window.innerWidth - 10) left = Math.max(10, clientX - r.width - pad);
  if (top + r.height > window.innerHeight - 10) top = Math.max(10, clientY - r.height - pad);
  tipEl.style.left = left + 'px';
  tipEl.style.top = top + 'px';
}
function hideTip() {
  tipEl.style.opacity = '0';
}

document.addEventListener('mouseover', e => {
  const h = e.target.closest('.help-icon');
  if (!h) return;
  const t = h.getAttribute('data-help-title') || '';
  const b = h.getAttribute('data-help-body') || '';
  showTip(`<div class="tip-title"><span>${t}</span></div><div style="color:var(--muted);line-height:1.45;">${b}</div>`, e.clientX, e.clientY);
});
document.addEventListener('mousemove', e => {
  if (e.target.closest('.help-icon')) {
    const r = tipEl.getBoundingClientRect();
    let left = e.clientX + 14, top = e.clientY + 14;
    if (left + r.width > window.innerWidth - 10) left = Math.max(10, e.clientX - r.width - 14);
    if (top + r.height > window.innerHeight - 10) top = Math.max(10, e.clientY - r.height - 14);
    tipEl.style.left = left + 'px';
    tipEl.style.top = top + 'px';
  }
});
document.addEventListener('mouseout', e => {
  if (e.target.closest('.help-icon')) hideTip();
});

function setTestMode(m, manual=false) {
  if (manual) userPinnedMode = true;
  testMode = m;
  const b12 = document.getElementById('btn-12');
  const b48 = document.getElementById('btn-48');
  b12.className = 'toggle-btn' + (m === '12' ? ' active-12' : '');
  b48.className = 'toggle-btn' + (m === '48' ? ' active-48' : '');
  const pill = document.getElementById('cohort-pill');
  const desc = document.getElementById('cohort-desc');
  const bt = document.getElementById('badge-test');
  const bv = document.getElementById('badge-val');
  if (m === '12') {
    pill.className = 'pill pill-12'; pill.textContent = '12-row Probes';
    bt.className = 'pill pill-12'; bt.textContent = '12r Probes';
    bv.className = 'pill pill-12'; bv.textContent = '12r Probes';
  } else {
    pill.className = 'pill pill-48'; pill.textContent = '48-row Full';
    bt.className = 'pill pill-48'; bt.textContent = '48r Full';
    bv.className = 'pill pill-48'; bv.textContent = '48r Full';
  }
  if (manual) refresh();
}

function fmt(v, d=5) { return (v === null || v === undefined || Number.isNaN(v)) ? '—' : Number(v).toFixed(d); }
function signed(v, d=5) { if (v === null || v === undefined || Number.isNaN(v)) return '—'; const s = v >= 0 ? '+' : ''; return s + Number(v).toFixed(d); }

function drawSeries(svgId, xs, series, yMinForced, yMaxForced, probeSteps=[], tooltipBuilder=null) {
  const svg = document.getElementById(svgId);
  if (!xs.length) {
    svg.innerHTML = '<text x="270" y="122" text-anchor="middle" fill="var(--muted)" font-size="13">Waiting for data...</text>';
    delete chartRegistry[svgId];
    return;
  }
  const W = 540, H = 245, pl = 58, pr = 16, pt = 22, pb = 30;
  const cw = W - pl - pr, ch = H - pt - pb;
  const xMin = xs[0], xMax = Math.max(xs[xs.length - 1], xMin + 1);
  let allY = [];
  series.forEach(S => S.ys.forEach(v => { if (v !== null && v !== undefined && !Number.isNaN(v)) allY.push(v); }));
  let yMin = yMinForced !== null ? yMinForced : (allY.length ? Math.min(...allY) : 0);
  let yMax = yMaxForced !== null ? yMaxForced : (allY.length ? Math.max(...allY) : 0.01);
  if (yMax <= yMin) { yMax = yMin + 0.01; }
  const pad = (yMax - yMin) * 0.10;
  if (yMinForced === null) yMin -= pad;
  if (yMaxForced === null) yMax += pad;

  const X = v => pl + ((v - xMin) / (xMax - xMin)) * cw;
  const Y = v => pt + ch - ((v - yMin) / (yMax - yMin)) * ch;

  let out = '';
  for (let i = 0; i <= 4; i++) {
    const val = yMin + ((yMax - yMin) * i) / 4;
    const yy = Y(val);
    out += `<line x1="${pl}" y1="${yy}" x2="${W-pr}" y2="${yy}" stroke="var(--border)" stroke-width="1"/>`;
    const lbl = Math.abs(val) < 0.01 && val !== 0 ? val.toFixed(4) : val.toFixed(3);
    out += `<text x="${pl-8}" y="${yy+4}" text-anchor="end" fill="var(--muted)" font-size="10.5">${lbl}</text>`;
  }
  if (yMin < 0 && yMax > 0) {
    const y0 = Y(0);
    out += `<line x1="${pl}" y1="${y0}" x2="${W-pr}" y2="${y0}" stroke="var(--muted)" stroke-width="1" stroke-dasharray="4 3"/>`;
  }
  probeSteps.forEach(ps => {
    if (ps >= xMin && ps <= xMax) {
      out += `<line x1="${X(ps)}" y1="${pt}" x2="${X(ps)}" y2="${pt+ch}" stroke="var(--c3)" stroke-opacity="0.38" stroke-width="1" stroke-dasharray="3 3"/>`;
    }
  });
  const xTicks = xs.length <= 7 ? xs : Array.from({length: 6}, (_, i) => Math.round(xMin + ((xMax - xMin) * i) / 5));
  xTicks.forEach(sv => {
    out += `<text x="${X(sv)}" y="${H-8}" text-anchor="middle" fill="var(--muted)" font-size="10.5">${sv}</text>`;
  });
  series.forEach(S => {
    const pts = [];
    xs.forEach((xv, idx) => {
      const yv = S.ys[idx];
      if (yv !== null && yv !== undefined && !Number.isNaN(yv)) pts.push(`${X(xv).toFixed(1)},${Y(yv).toFixed(1)}`);
    });
    if (pts.length >= 2) {
      out += `<polyline fill="none" stroke="${S.color}" stroke-width="${S.w||2.2}" ${S.dash ? 'stroke-dasharray="4 3"' : ''} points="${pts.join(' ')}" stroke-linecap="round" stroke-linejoin="round"/>`;
    }
    if (S.dots) {
      xs.forEach((xv, idx) => {
        const yv = S.ys[idx];
        if (yv !== null && yv !== undefined && !Number.isNaN(yv)) {
          out += `<circle cx="${X(xv).toFixed(1)}" cy="${Y(yv).toFixed(1)}" r="4.2" fill="${S.color}" stroke="var(--card)" stroke-width="1.2"/>`;
        }
      });
    }
  });
  let lx = pl + 6;
  series.filter(S => S.label).forEach(S => {
    out += `<rect x="${lx}" y="5" width="9" height="9" rx="2" fill="${S.color}"/>`;
    out += `<text x="${lx+13}" y="13" fill="var(--fg)" font-size="11">${S.label}</text>`;
    lx += S.label.length * 6.5 + 24;
  });
  out += `<line id="${svgId}-hover-x" x1="0" y1="${pt}" x2="0" y2="${pt+ch}" stroke="var(--fg)" stroke-opacity="0.35" stroke-width="1" stroke-dasharray="2 2" style="display:none"/>`;
  out += `<g id="${svgId}-hover-dots" style="display:none"></g>`;
  svg.innerHTML = out;

  chartRegistry[svgId] = { xs, series, W, H, pl, pr, pt, ch, X, Y, tooltipBuilder };
  if (!svg.dataset.bound) {
    svg.dataset.bound = '1';
    svg.addEventListener('mousemove', ev => {
      const cfg = chartRegistry[svgId];
      if (!cfg || !cfg.xs.length) return;
      const rect = svg.getBoundingClientRect();
      const mx = ((ev.clientX - rect.left) / rect.width) * cfg.W;
      if (mx < cfg.pl - 12 || mx > cfg.W - cfg.pr + 12) {
        hideHover(svgId);
        return;
      }
      let bestIdx = 0, bestDist = Infinity;
      cfg.xs.forEach((xv, i) => {
        const d = Math.abs(cfg.X(xv) - mx);
        if (d < bestDist) { bestDist = d; bestIdx = i; }
      });
      const xv = cfg.xs[bestIdx];
      const cx = cfg.X(xv);
      const hx = document.getElementById(svgId + '-hover-x');
      const hd = document.getElementById(svgId + '-hover-dots');
      if (hx) { hx.setAttribute('x1', cx.toFixed(1)); hx.setAttribute('x2', cx.toFixed(1)); hx.style.display = ''; }
      if (hd) {
        let dHtml = '';
        cfg.series.forEach(S => {
          const yv = S.ys[bestIdx];
          if (yv !== null && yv !== undefined && !Number.isNaN(yv)) {
            dHtml += `<circle cx="${cx.toFixed(1)}" cy="${cfg.Y(yv).toFixed(1)}" r="5.5" fill="${S.color}" stroke="#fff" stroke-width="1.6"/>`;
          }
        });
        hd.innerHTML = dHtml;
        hd.style.display = '';
      }
      const html = cfg.tooltipBuilder
        ? cfg.tooltipBuilder(bestIdx, xv)
        : defaultTip(xv, cfg.series, bestIdx);
      if (html) showTip(html, ev.clientX, ev.clientY);
    });
    svg.addEventListener('mouseleave', () => hideHover(svgId));
  }
}

function hideHover(svgId) {
  const hx = document.getElementById(svgId + '-hover-x');
  const hd = document.getElementById(svgId + '-hover-dots');
  if (hx) hx.style.display = 'none';
  if (hd) hd.style.display = 'none';
  hideTip();
}

function defaultTip(step, series, idx) {
  let rows = '';
  series.forEach(S => {
    const v = S.ys[idx];
    if (v === null || v === undefined || Number.isNaN(v)) return;
    const lbl = S.label || S.tipLabel || 'Series';
    rows += `<div class="tip-row"><span class="tip-label"><span class="tip-dot" style="background:${S.color}"></span>${lbl}</span><strong>${Number(v).toFixed(4)}</strong></div>`;
  });
  return `<div class="tip-title"><span>Step ${step}</span></div>${rows}`;
}

let selectedRun = '';
function selectRun(r) {
  selectedRun = r || '';
  refresh();
}

async function refresh() {
  try {
    const q = selectedRun ? `&run=${encodeURIComponent(selectedRun)}` : '';
    const r = await fetch('/api/status?_=' + Date.now() + q);
    const d = await r.json();
    const sel = document.getElementById('run-select');
    if (sel && Array.isArray(d.available_runs)) {
      const curVal = selectedRun || d.run_name || '';
      const optsHtml = d.available_runs.map(rn => `<option value="${rn}" ${rn === curVal ? 'selected' : ''}>${rn}</option>`).join('');
      if (sel.innerHTML !== optsHtml) sel.innerHTML = optsHtml;
    }
    document.getElementById('live-badge').textContent = '● LIVE · 5s refresh';
    const steps = d.steps || [];
    const vals = d.vals || [];
    const meta = d.meta || {};
    const last = steps[steps.length - 1];
    const totalSteps = meta.total_steps || 600;
    const freezeSteps = meta.freeze_lora_steps || 0;
    const curStep = last ? last.s : 0;
    const pct = Math.min(100, (curStep / totalSteps) * 100);
    document.getElementById('prog-bar').style.width = pct.toFixed(1) + '%';
    const dataEp = meta.sup_total ? (meta.sup_seen / meta.sup_total) : 0;
    const loraEp = meta.sup_total ? (meta.lora_sup_seen / meta.sup_total) : 0;
    let phaseLabel = '';
    if (freezeSteps > 0 && curStep < freezeSteps) {
      phaseLabel = `Phase A (Loop Gates Only, LoRAs Frozen ${curStep}/${freezeSteps}) · Pass ${dataEp.toFixed(2)}`;
    } else if (freezeSteps > 0) {
      phaseLabel = `Phase B · Epoch ${dataEp.toFixed(2)} (LoRA Ep ${loraEp.toFixed(2)})`;
    } else {
      phaseLabel = `Epoch ${dataEp.toFixed(2)}`;
    }
    document.getElementById('prog-label').textContent =
      `${phaseLabel} · Step ${curStep} / ${totalSteps} (${pct.toFixed(1)}%)`;

    const recent = steps.slice(Math.max(0, steps.length - 30));
    const avgS = recent.length ? recent.reduce((a, b) => a + b.t, 0) / recent.length : 45;
    const next100 = Math.ceil((curStep + 1) / 100) * 100;
    const etaNext = Math.max(0, (next100 - curStep) * avgS / 60);
    const eta300 = Math.max(0, (300 - curStep) * avgS / 3600);
    const eta600 = Math.max(0, (totalSteps - curStep) * avgS / 3600);
    document.getElementById('eta-label').textContent =
      `Avg ${avgS.toFixed(1)}s/step · @${next100} in ${etaNext.toFixed(0)}m` +
      (curStep < 300 ? ` · @300 in ${eta300.toFixed(1)}h` : '') +
      ` · @${totalSteps} in ${eta600.toFixed(1)}h`;

    const codaArr = meta.coda_adapted || [];
    const codaDesc = codaArr.length === 2
      ? `Core L24–35 + Coda L36–37 (L38–39 FROZEN) · T=1..${meta.max_passes || 4} · ${meta.sup_total || '?'} sup + ${meta.ret_total || '?'} ret · Lossless MXFP4/MXFP8`
      : `Core L24–35 + Coda L36–39 · Lossless MXFP4/MXFP8`;
    document.getElementById('subtitle').textContent = `Updated ${d.now} · ${codaDesc}`;

    const probes = vals.filter(v => v.nll_by_T && v.nll_by_T['2'] !== undefined);
    const probes12 = probes.filter(v => v.event === 'probe_val');
    const vals48 = probes.filter(v => v.event === 'val');

    // Auto-select 48-row Full as soon as the first full val (Step 50) lands unless user pinned 12r
    if (!userPinnedMode) {
      const autoMode = vals48.length >= 1 ? '48' : '12';
      if (testMode !== autoMode) setTestMode(autoMode, false);
    }
    const use48 = (testMode === '48') && vals48.length >= 1;
    const activePts = use48 ? vals48 : probes12;
    const activeTag = use48 ? '48r' : '12r';
    const activeName = use48 ? '48-row Full' : '12-row Probe';

    const b12El = document.getElementById('btn-12');
    const b48El = document.getElementById('btn-48');
    if (b12El) b12El.textContent = `12-row Probes (every ${meta.probe_val_every || 25} · ${probes12.length} pt${probes12.length === 1 ? '' : 's'})`;
    if (b48El) b48El.textContent = `48-row Full (every ${meta.val_every || 50} · ${vals48.length} pt${vals48.length === 1 ? '' : 's'})`;
    const cDescEl = document.getElementById('cohort-desc');
    if (cDescEl) {
      const refStock = activePts.length ? fmt(activePts[0].nll_by_T['1'], 4) : '—';
      cDescEl.textContent = use48
        ? `Authoritative 48-row holdout every ${meta.val_every || 50} steps (Stock ${refStock}) · steps: ${vals48.map(v => v.step).join(', ')}`
        : `Fast 12-row pulse every ${meta.probe_val_every || 25} steps (Stock ${refStock}) · steps: ${probes12.map(v => v.step).join(', ') || 'none yet'}`;
    }

    const hasT3 = (meta.max_passes || 3) >= 3 || probes.some(p => p.nll_by_T && p.nll_by_T['3'] !== undefined);
    const hasT4 = (meta.max_passes || 4) >= 4 || probes.some(p => p.nll_by_T && p.nll_by_T['4'] !== undefined);
    const hasStop = (meta.lam_stop || 0) > 0 || steps.some(x => (x.stop || 0) > 0);

    const gatesSubEl = document.getElementById('gates-sub-tag');
    if (gatesSubEl) gatesSubEl.textContent = meta.is_dpo ? 'Pref Acc (p1) · Grad Norm (p2)' : (hasT4 ? 'p1 (T=2) · p2 (T=3) · p3 (T=4)' : (hasT3 ? 'p1 (T=2) · p2 (T=3)' : 'p1 gs (T=2) · p1 gm (T=2)'));
    const klTitleEl = document.getElementById('kl-title');
    if (klTitleEl) klTitleEl.innerHTML = hasStop ? 'KL Anchor &amp; <code>&lt;/think&gt;</code> Stop Guard' : 'KL Retention Anchor';
    const vhTitleEl = document.getElementById('val-hist-title');
    if (vhTitleEl) vhTitleEl.innerHTML = `Validation History (<code>probe_val</code> every ${meta.probe_val_every || 25} steps · full 48-row <code>val</code> every ${meta.val_every || 50})`;

    const lp12 = probes12[probes12.length - 1];
    const lp48 = vals48[vals48.length - 1];
    const lp = activePts[activePts.length - 1] || probes[probes.length - 1];
    const lpAbl = [...activePts].reverse().find(v => v.loop_gain_by_T && v.loop_gain_by_T['2'] !== undefined) || lp;
    const g2 = lpAbl && lpAbl.loop_gain_by_T ? lpAbl.loop_gain_by_T['2'] : null;
    const g3 = lpAbl && lpAbl.loop_gain_by_T ? lpAbl.loop_gain_by_T['3'] : null;
    const g4 = lpAbl && lpAbl.loop_gain_by_T ? lpAbl.loop_gain_by_T['4'] : null;
    const st2 = lpAbl && lpAbl.loop_state_gain_by_T ? lpAbl.loop_state_gain_by_T['2'] : null;
    const gainTitle = hasT4 ? 'T=2 / T=3 / T=4' : (hasT3 ? 'T=2 / T=3' : 'T=2');
    const gainValStr = hasT4
      ? `${signed(g2, 4)} / ${signed(g3, 4)} / ${signed(g4, 4)}`
      : (hasT3 ? `${signed(g2, 4)} / ${signed(g3, 4)}` : `${signed(g2, 4)}`);
    const gateTitle = meta.is_dpo ? 'Acc / Grad' : (hasT4 ? 'p1 / p2 / p3' : (hasT3 ? 'p1 / p2' : 'p1 gs / gm'));
    const gateValStr = hasT4
      ? `${last ? fmt(last.p1, 4) : '—'} / ${last ? fmt(last.p2, 4) : '—'} / ${last ? fmt(last.p3, 4) : '—'}`
      : `${last ? fmt(last.p1, 4) : '—'} / ${last ? fmt(last.p2, 4) : '—'}`;
    const gateSubStr = meta.is_dpo ? 'Pair win rate &amp; grad norm' : (hasT4 ? 'Pass 2, 3 &amp; 4 entry valves' : (hasT3 ? 'Pass 2 &amp; 3 entry valves' : 'Dedicated Pass 2 (T=2) gs &amp; gm'));
    const stopSubStr = hasStop ? ` · Stop: ${last ? fmt(last.stop, 4) : '—'}` : '';
    document.getElementById('kpis').innerHTML = `
      <div class="card">
        <div class="k">Latest Step <span class="help-icon" data-help-title="Training Step & Peak RAM" data-help-body="Current optimizer step out of ${totalSteps}, plus peak Apple Silicon unified memory used by MLX during training.">?</span></div>
        <div class="v">${curStep} / ${totalSteps}</div>
        <div class="sub">Peak RAM ${last ? last.peak.toFixed(1) : '—'} GB · ${avgS.toFixed(1)}s/step</div>
      </div>
      <div class="card">
        <div class="k">Loop Gain (${activeTag} @${lp ? lp.step : '—'}) <span class="help-icon" data-help-title="True Loop Gain (${gainTitle})" data-help-body="How much lower validation error is with loop passes ON vs Gates=0 (LoRA only) on the selected cohort (${activeName}). Positive green numbers mean extra loop passes genuinely help!">?</span></div>
        <div class="v ${g2 > 0 ? 'ok' : (g2 < 0 ? 'warn' : '')}" style="font-size:16.5px">${gainValStr}</div>
        <div class="sub">T=2 State: <strong>${signed(st2, 4)}</strong> · ${activeName}</div>
      </div>
      <div class="card">
        <div class="k">Pass Gates (${gateTitle}) <span class="help-icon" data-help-title="Pass Entry Valves (gs_absmax)" data-help-body="Strength of the learned feedback valve for Pass 2 (p1) and Pass 3 (p2)${hasT4 ? ', and Pass 4 (p3)' : ''}. Zero = Stock model. Growing smoothly to ~0.04–0.12 = healthy loop activation.">?</span></div>
        <div class="v p1" style="font-size:16.5px">${gateValStr}</div>
        <div class="sub">${gateSubStr}</div>
      </div>
      <div class="card">
        <div class="k">Latest KL Anchor <span class="help-icon" data-help-title="KL Retention Anchor" data-help-body="KL divergence vs frozen Stock DS4.1 on retention rows. Keeps general ability intact while learning loop reasoning.">?</span></div>
        <div class="v">${last ? fmt(last.kl, 4) : '—'}</div>
        <div class="sub">Batch CE: ${last && last.ce !== null ? fmt(last.ce, 4) : '—'}${stopSubStr}</div>
      </div>
    `;

    const xs = steps.map(x => x.s);
    const probeSteps = probes.map(p => p.step);

    const gateSeries = [
      { label: meta.is_dpo ? 'Pair Acc' : (hasT3 ? 'p1 (T=2)' : 'p1 gs (T=2)'), color: 'var(--c1)', ys: steps.map(x => x.p1) },
      { label: meta.is_dpo ? 'Grad Norm' : (hasT3 ? 'p2 (T=3)' : 'p1 gm (T=2)'), color: 'var(--c3)', ys: steps.map(x => x.p2) },
    ];
    if (hasT4) gateSeries.push({ label: 'p3 (T=4)', color: 'var(--c4)', ys: steps.map(x => x.p3) });

    drawSeries('svg-gates', xs, gateSeries, 0, null, probeSteps, (idx, st) => {
      const s = steps[idx];
      const phase = (freezeSteps > 0 && st <= freezeSteps) ? 'Phase A · LoRA Frozen' : 'Phase B · Unfrozen';
      return `
        <div class="tip-title"><span>Step ${st}</span><span class="muted">${phase}</span></div>
        <div class="tip-row"><span class="tip-label"><span class="tip-dot" style="background:var(--c1)"></span>p1 (Pass 2 · T=2)</span><strong>${fmt(s.p1, 4)}</strong></div>
        <div class="tip-row"><span class="tip-label"><span class="tip-dot" style="background:var(--c3)"></span>p2 (Pass 3 · T=3)</span><strong>${fmt(s.p2, 4)}</strong></div>
        ${hasT4 ? `<div class="tip-row"><span class="tip-label"><span class="tip-dot" style="background:var(--c4)"></span>p3 (Pass 4 · T=4)</span><strong>${fmt(s.p3, 4)}</strong></div>` : ''}
        <div class="tip-note">Higher = stronger recurrent residual injection from the previous pass.</div>
      `;
    });

    const ma = steps.map((_, i) => {
      const sl = steps.slice(Math.max(0, i - 8), i + 1).filter(x => x.ce !== null && x.ce !== undefined);
      return sl.length ? sl.reduce((a, b) => a + b.ce, 0) / sl.length : null;
    });
    drawSeries('svg-ce', xs, [
      { label: '', tipLabel: 'Raw batch CE', color: 'var(--muted)', ys: steps.map(x => x.ce), w: 1.0, dash: true },
      { label: 'CE (9-step MA)', color: 'var(--c1)', ys: ma, w: 2.5 }
    ], 0, null, probeSteps, (idx, st) => {
      const s = steps[idx];
      return `
        <div class="tip-title"><span>Step ${st}</span><span class="muted">${s.t.toFixed(1)}s</span></div>
        <div class="tip-row"><span class="tip-label"><span class="tip-dot" style="background:var(--c1)"></span>9-step Avg CE</span><strong>${fmt(ma[idx], 4)}</strong></div>
        <div class="tip-row"><span class="tip-label"><span class="tip-dot" style="background:var(--muted)"></span>Raw Batch CE</span><strong>${s.ce !== null ? fmt(s.ce, 4) : 'ret-only'}</strong></div>
        <div class="tip-note">Lower = model predicts verified concise reasoning tokens more accurately.</div>
      `;
    });

    const klSeries = [{ label: 'KL anchor', color: 'var(--c3)', ys: steps.map(x => x.kl) }];
    if (hasStop) klSeries.push({ label: 'Stop guard', color: 'var(--warn)', ys: steps.map(x => x.stop) });
    drawSeries('svg-kl', xs, klSeries, 0, null, probeSteps, (idx, st) => {
      const s = steps[idx];
      return `
        <div class="tip-title"><span>Step ${st}</span></div>
        <div class="tip-row"><span class="tip-label"><span class="tip-dot" style="background:var(--c3)"></span>KL Anchor</span><strong>${fmt(s.kl, 4)}</strong></div>
        ${hasStop ? `<div class="tip-row"><span class="tip-label"><span class="tip-dot" style="background:var(--warn)"></span>Stop Guard</span><strong>${fmt(s.stop, 4)}</strong></div>` : ''}
        <div class="tip-note">Measures drift from frozen Stock logits. Staying near 0.01–0.12 prevents forgetting.</div>
      `;
    });

    if (!activePts.length) {
      const msg = use48
        ? `Waiting for first full 48-row validation checkpoint (Step ${meta.val_every || 50})...`
        : `Waiting for first 12-row probe checkpoint (Step ${meta.probe_val_every || 25})...`;
      document.getElementById('svg-test').innerHTML = `<text x="270" y="122" text-anchor="middle" fill="var(--muted)" font-size="13">${msg}</text>`;
      document.getElementById('svg-val').innerHTML = `<text x="270" y="122" text-anchor="middle" fill="var(--muted)" font-size="13">${msg}</text>`;
    } else {
      const hasInitZero = activePts.length > 0 && activePts[0].step === 0;
      const vxs = hasInitZero ? activePts.map(p => p.step) : [0, ...activePts.map(p => p.step)];
      const stockRef = activePts[0].nll_by_T['1'];
      document.getElementById('sub-test').textContent =
        `Showing ${activePts.length} ${activeName} checkpoint${activePts.length > 1 ? 's' : ''} · Stock baseline = ${fmt(stockRef, 4)} · hover for exact NLL`;
      document.getElementById('sub-val').textContent =
        `Dashed 0 = Gates=0 (LoRA only) · ↓ below 0 means looping beats LoRA-only (${activePts.length} ${activeName} pts)`;

      const vGridSteps = activePts.filter(p => p.step > 0).map(p => p.step);
      const pad0 = arr => hasInitZero ? arr : [0, ...arr];

      const testSeries = [
        { label: `Gates=0 (${activeTag})`, color: 'var(--warn)', ys: pad0(activePts.map(p => (p.nll_by_T_gates0 && p.nll_by_T_gates0['2'] !== undefined) ? (p.nll_by_T_gates0['2'] - p.nll_by_T['1']) : null)), dash: true, dots: true, w: 1.8 },
        { label: `T=2 (${activeTag})`, color: 'var(--c1)', ys: pad0(activePts.map(p => p.nll_by_T['2'] - p.nll_by_T['1'])), dots: true, w: 2.5 },
      ];
      if (hasT3) {
        testSeries.push({ label: `T=3 (${activeTag})`, color: 'var(--c3)', ys: pad0(activePts.map(p => p.nll_by_T['3'] !== undefined ? (p.nll_by_T['3'] - p.nll_by_T['1']) : null)), dots: true, w: 2.5 });
      }
      if (hasT4) {
        testSeries.push({ label: `T=4 (${activeTag})`, color: 'var(--c4)', ys: pad0(activePts.map(p => p.nll_by_T['4'] !== undefined ? (p.nll_by_T['4'] - p.nll_by_T['1']) : null)), dots: true, w: 2.2 });
      }

      drawSeries('svg-test', vxs, testSeries, null, 0.002, vGridSteps, (idx, st) => {
        if (!hasInitZero && idx === 0) {
          return `<div class="tip-title"><span>Step 0 (Baseline)</span><span class="pill ${use48 ? 'pill-48' : 'pill-12'}">${activeTag}</span></div>
            <div class="tip-row"><span class="tip-label">Stock T=1 NLL</span><strong>${fmt(stockRef, 5)}</strong></div>
            <div class="tip-note">Untrained Stock DeepSeek-V4.1 reference (Δ = 0.00000).</div>`;
        }
        const p = activePts[hasInitZero ? idx : idx - 1];
        const s1 = p.nll_by_T['1'];
        const g0 = (p.nll_by_T_gates0 || {})['2'];
        const t2 = p.nll_by_T['2'], t3 = p.nll_by_T['3'], t4 = p.nll_by_T['4'];
        return `
          <div class="tip-title"><span>Step ${st}${st === 0 ? ' (SFT Init)' : ''} (${p.t_val_s ? p.t_val_s.toFixed(0)+'s' : 'init'})</span><span class="pill ${use48 ? 'pill-48' : 'pill-12'}">${activeName}</span></div>
          <div class="tip-row"><span class="tip-label">Stock T=1</span><strong>${fmt(s1, 5)}</strong></div>
          <div class="tip-row"><span class="tip-label"><span class="tip-dot" style="background:var(--warn)"></span>Gates=0 (LoRA only)</span><strong>${g0 !== undefined ? signed(g0 - s1, 5)+' ('+fmt(g0, 5)+')' : '— (fast T=2 val)'}</strong></div>
          <div class="tip-row"><span class="tip-label"><span class="tip-dot" style="background:var(--c1)"></span>T=2 Loop</span><strong>${signed(t2 - s1, 5)} (${fmt(t2, 5)})</strong></div>
          ${hasT3 ? `<div class="tip-row"><span class="tip-label"><span class="tip-dot" style="background:var(--c3)"></span>T=3 Loop</span><strong>${t3 !== undefined ? signed(t3 - s1, 5)+' ('+fmt(t3, 5)+')' : '—'}</strong></div>` : ''}
          ${hasT4 ? `<div class="tip-row"><span class="tip-label"><span class="tip-dot" style="background:var(--c4)"></span>T=4 Loop</span><strong>${t4 !== undefined ? signed(t4 - s1, 5)+' ('+fmt(t4, 5)+')' : '—'}</strong></div>` : ''}
          <div class="tip-note">More negative = lower test error than Stock. Lines below amber Gates=0 mean looping beats LoRA-only!</div>
        `;
      });

      const valSeries = [
        { label: `T=2 Δ (${activeTag})`, color: 'var(--c1)', ys: pad0(activePts.map(p => (p.loop_gain_by_T && p.loop_gain_by_T['2'] !== undefined) ? -p.loop_gain_by_T['2'] : null)), dots: true, w: 2.4 },
        { label: `T=2 State Δ`, color: 'var(--c2)', ys: pad0(activePts.map(p => { const v = (p.loop_state_gain_by_T || {})['2']; return v !== undefined && v !== null ? -v : null; })), dots: true, w: 2.2, dash: true }
      ];
      if (hasT3) {
        valSeries.splice(1, 0, { label: `T=3 Δ (${activeTag})`, color: 'var(--c3)', ys: pad0(activePts.map(p => (p.loop_gain_by_T && p.loop_gain_by_T['3'] !== undefined) ? -p.loop_gain_by_T['3'] : null)), dots: true, w: 2.4 });
      }
      if (hasT4) {
        valSeries.splice(2, 0, { label: `T=4 Δ (${activeTag})`, color: 'var(--c4)', ys: pad0(activePts.map(p => (p.loop_gain_by_T && p.loop_gain_by_T['4'] !== undefined) ? -p.loop_gain_by_T['4'] : null)), dots: true, w: 2.2 });
      }

      drawSeries('svg-val', vxs, valSeries, null, null, vGridSteps, (idx, st) => {
        if (!hasInitZero && idx === 0) {
          return `<div class="tip-title"><span>Step 0 (Baseline)</span><span class="pill ${use48 ? 'pill-48' : 'pill-12'}">${activeTag}</span></div>
            <div class="tip-note">Gates start at 0.0, so Δ vs Gates=0 starts at exactly 0.00000.</div>`;
        }
        const p = activePts[hasInitZero ? idx : idx - 1];
        const lg = p.loop_gain_by_T || {};
        const sg = p.loop_state_gain_by_T || {};
        const d2 = lg['2'] !== undefined ? -lg['2'] : null;
        const d3 = lg['3'] !== undefined ? -lg['3'] : null;
        const d4 = lg['4'] !== undefined ? -lg['4'] : null;
        const ds2 = sg['2'] !== undefined ? -sg['2'] : null;
        return `
          <div class="tip-title"><span>Step ${st}${st === 0 ? ' (SFT Init)' : ''} (${p.t_val_s ? p.t_val_s.toFixed(0)+'s' : 'init'})</span><span class="pill ${use48 ? 'pill-48' : 'pill-12'}">${activeName}</span></div>
          <div class="tip-row"><span class="tip-label"><span class="tip-dot" style="background:var(--c1)"></span>T=2 vs Gates=0</span><strong class="${d2!==null?(d2<0?'ok':'neg'):''}">${signed(d2, 5)}</strong></div>
          <div class="tip-row"><span class="tip-label"><span class="tip-dot" style="background:var(--c2)"></span>T=2 State Δ</span><strong class="${ds2!==null?(ds2<0?'ok':'neg'):''}">${signed(ds2, 5)}</strong></div>
          ${hasT3 ? `<div class="tip-row"><span class="tip-label"><span class="tip-dot" style="background:var(--c3)"></span>T=3 vs Gates=0</span><strong class="${d3!==null?(d3<0?'ok':'neg'):''}">${signed(d3, 5)}</strong></div>` : ''}
          ${hasT4 ? `<div class="tip-row"><span class="tip-label"><span class="tip-dot" style="background:var(--c4)"></span>T=4 vs Gates=0</span><strong class="${d4!==null?(d4<0?'ok':'neg'):''}">${signed(d4, 5)}</strong></div>` : ''}
          <div class="tip-note">Negative (below 0) = lower error than Gates=0 (LoRA-only), matching the left chart!</div>
        `;
      });
    }

    const fmtCell = v => v === null || v === undefined ? '—' : `<strong class="${v > 0 ? 'ok' : (v < 0 ? 'neg' : '')}">${signed(v, 5)}</strong>`;
    document.getElementById('ab-box').innerHTML = `
      <table>
        <thead>
          <tr>
            <th>Metric</th>
            <th><span class="pill pill-12">12r Probe</span> ${lp12 ? '@'+lp12.step : ''}</th>
            <th><span class="pill pill-48">48r Full</span> ${lp48 ? '@'+lp48.step : ''}</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>Stock T=1 Baseline</td><td>${lp12 ? fmt(lp12.nll_by_T['1'], 5) : '—'}</td><td>${lp48 ? fmt(lp48.nll_by_T['1'], 5) : '—'}</td></tr>
          <tr><td>Best Δ Error vs Stock</td>
            <td class="ok"><strong>${lp12 ? signed(Math.min(lp12.nll_by_T['2'], lp12.nll_by_T['3'] ?? 99, hasT4 ? (lp12.nll_by_T['4'] ?? 99) : 99) - lp12.nll_by_T['1'], 5) : '—'}</strong></td>
            <td class="ok"><strong>${lp48 ? signed(Math.min(lp48.nll_by_T['2'], lp48.nll_by_T['3'] ?? 99, hasT4 ? (lp48.nll_by_T['4'] ?? 99) : 99) - lp48.nll_by_T['1'], 5) : '—'}</strong></td>
          </tr>
          <tr><td>T=2 Gain (vs Gates=0)</td><td>${lp12 && lp12.loop_gain_by_T ? fmtCell(lp12.loop_gain_by_T['2']) : '—'}</td><td>${lp48 && lp48.loop_gain_by_T ? fmtCell(lp48.loop_gain_by_T['2']) : (lpAbl && lpAbl.loop_gain_by_T ? fmtCell(lpAbl.loop_gain_by_T['2']) : '—')}</td></tr>
          <tr><td>T=2 State Gain</td><td>${lp12 ? fmtCell((lp12.loop_state_gain_by_T||{})['2']) : '—'}</td><td>${lp48 && lp48.loop_state_gain_by_T ? fmtCell((lp48.loop_state_gain_by_T||{})['2']) : (lpAbl ? fmtCell((lpAbl.loop_state_gain_by_T||{})['2']) : '—')}</td></tr>
          <tr><td>${hasT4 ? 'T=3 / T=4 Gain' : 'T=3 Gain (vs Gates=0)'}</td>
            <td>${lp12 && lp12.loop_gain_by_T ? (hasT4 ? fmtCell(lp12.loop_gain_by_T['3']) + ' / ' + fmtCell(lp12.loop_gain_by_T['4']) : fmtCell(lp12.loop_gain_by_T['3'])) : '—'}</td>
            <td>${lp48 && lp48.loop_gain_by_T ? (hasT4 ? fmtCell(lp48.loop_gain_by_T['3']) + ' / ' + fmtCell(lp48.loop_gain_by_T['4']) : fmtCell(lp48.loop_gain_by_T['3'])) : '—'}</td>
          </tr>
          <tr><td>Val Duration</td><td>${lp12 && lp12.t_val_s ? lp12.t_val_s.toFixed(1)+'s' : '—'}</td><td>${lp48 && lp48.t_val_s ? lp48.t_val_s.toFixed(1)+'s' : '—'}</td></tr>
        </tbody>
      </table>
      <div class="muted" style="margin-top:8px;">12r Probe is a fast fixed subset for mid-run trend checks; 48r Full is the authoritative held-out evaluation cohort.</div>
    `;

    const theadEl = document.getElementById('val-thead');
    if (theadEl) {
      theadEl.innerHTML = `<tr>
        <th>Step</th><th>Cohort</th><th>Time</th>
        <th>T=1 Stock</th><th>Gates=0</th><th>T=2</th><th>T=3</th>${hasT4 ? '<th>T=4</th>' : ''}
        <th>T=2 Gain</th><th>T=2 State</th><th>T=3 Gain</th>${hasT4 ? '<th>T=4 Gain</th>' : ''}
      </tr>`;
    }

    document.getElementById('val-table').innerHTML = vals.map(v => {
      const n = v.nll_by_T || {};
      const g0 = (v.nll_by_T_gates0 || {})['2'] ?? (v.nll_by_T_gates0 || {})['3'];
      const lg = v.loop_gain_by_T || {};
      const sg = v.loop_state_gain_by_T || {};
      const is48 = v.event === 'val';
      const pill = is48
        ? `<span class="pill pill-48">${v.rows}r full</span>`
        : `<span class="pill pill-12">${v.rows}r probe</span>`;
      const cls = val => (val === null || val === undefined) ? '' : (val > 0 ? 'ok' : (val < 0 ? 'neg' : ''));
      return `<tr>
        <td><strong>${v.step}</strong></td>
        <td>${pill}</td>
        <td>${v.t_val_s ? v.t_val_s.toFixed(0)+'s' : '—'}</td>
        <td>${fmt(n['1'], 5)}</td>
        <td>${fmt(g0, 5)}</td>
        <td><strong>${fmt(n['2'], 5)}</strong></td>
        <td>${fmt(n['3'], 5)}</td>
        ${hasT4 ? `<td>${fmt(n['4'], 5)}</td>` : ''}
        <td class="${cls(lg['2'])}"><strong>${signed(lg['2'], 5)}</strong></td>
        <td class="${cls(sg['2'])}"><strong>${signed(sg['2'], 5)}</strong></td>
        <td class="${cls(lg['3'])}">${signed(lg['3'], 5)}</td>
        ${hasT4 ? `<td class="${cls(lg['4'])}">${signed(lg['4'], 5)}</td>` : ''}
      </tr>`;
    }).join('');

    if (d.run_name) {
      document.getElementById('run-title').textContent = `DS4.1 Loop Adapter [${d.run_name}] — Live Mission Control`;
    }

    const v3 = d.v3 || {};
    const inflight = v3.in_flight || {};
    const inflightKeys = Object.keys(inflight);
    const r1Conc = v3.concurrency ?? 14;
    document.getElementById('v3-meta').innerHTML =
      `Ring 1 (:18091) · conc=${r1Conc}/16 (2 StarGate slots free) · m=${v3.m_target ?? 20} · <a href="http://127.0.0.1:8767/" target="_blank">Open Data-Gen Studio ↗</a>`;
    document.getElementById('v3-kpis').innerHTML = `
      <div class="card"><div class="k">Kept Wilks Traces</div><div class="v ok">${v3.kept_total ?? 0} / ${v3.target_kept ?? 500}</div><div class="sub">LC: ${v3.lc_kept ?? 0} · Math: ${v3.math_kept ?? 0} · C11/Multi: ${v3.multilang_kept ?? 0}</div></div>
      <div class="card"><div class="k">Paired DPO Rows</div><div class="v p2">${v3.dpo_total ?? 0}</div><div class="sub">Same-prompt shortest-pass vs longest-pass</div></div>
      <div class="card"><div class="k">Stock Thinking Retention</div><div class="v p1">${v3.ret_total ?? 0} / ${v3.thinking_ret_target ?? 142}</div><div class="sub">Anchors KL &amp; preserves Stock voice</div></div>
      <div class="card"><div class="k">Active Tasks In-Flight</div><div class="v">${inflightKeys.length}</div><div class="sub">Direct Ring 1 · ${r1Conc}/16 slots · 2 StarGate free</div></div>
    `;
    document.getElementById('v3-inflight').innerHTML = inflightKeys.map(k => {
      const it = inflight[k];
      const best = (it.valid_toks && it.valid_toks.length) ? ` · min ${Math.min(...it.valid_toks)}t` : '';
      return `<span class="chip"><strong>${k.replace('v3_','')}</strong> · ${it.m}/${it.m_target} pass (${it.rollouts} runs${best})</span>`;
    }).join('');
  } catch (e) {
    document.getElementById('live-badge').textContent = '● RECONNECTING...';
  }
}
refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>
"""


from urllib.parse import parse_qs, urlparse


def _available_runs() -> list[str]:
    logs = sorted(RUNS_DIR.glob("*/log.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.parent.name for p in logs]


def _latest_log(requested: str | None = None) -> tuple[str, Path | None]:
    logs = sorted(RUNS_DIR.glob("*/log.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not logs:
        return ("none", None)
    if requested:
        for p in logs:
            if p.parent.name == requested:
                return (p.parent.name, p)
    return (logs[0].parent.name, logs[0])


def _count_lines(p: Path) -> int:
    return sum(1 for line in p.open() if line.strip()) if p.is_file() else 0


def _read_v3() -> dict:
    out: dict = {}
    if V3_STATUS.is_file():
        try:
            out = json.loads(V3_STATUS.read_text())
        except Exception:
            out = {}
    src_counts: Counter[str] = Counter()
    kept_total = 0
    if V3_KEPT.is_file():
        for line in V3_KEPT.read_text().splitlines():
            if not line.strip():
                continue
            kept_total += 1
            try:
                src = json.loads(line).get("source") or ""
                src_counts[src] += 1
            except Exception:
                pass
    out["kept_total"] = kept_total
    out["lc_kept"] = sum(v for k, v in src_counts.items() if "leetcode" in k)
    out["math_kept"] = sum(v for k, v in src_counts.items() if "math" in k and "gamedev" not in k)
    out["multilang_kept"] = sum(
        v for k, v in src_counts.items()
        if any(tag in k for tag in ("c11", "cpp20", "rust", "ts_", "gamedev"))
    )
    out["dpo_total"] = _count_lines(V3_DPO)
    out["ret_total"] = _count_lines(V3_RET)
    return out


def read_status(requested_run: str | None = None) -> dict:
    steps, vals = [], []
    run_name, log_path = _latest_log(requested_run)
    meta = {
        "is_dpo": False,
        "total_steps": 600,
        "freeze_lora_steps": 0,
        "sup_total": 0,
        "ret_total": 0,
        "val_total": 0,
        "sup_seen": 0,
        "ret_seen": 0,
        "lora_sup_seen": 0,
        "coda_adapted": [],
        "max_passes": 4,
        "lam_stop": 0.0,
        "val_every": 50,
        "probe_val_every": 25,
    }
    if log_path and log_path.is_file():
        run_json = log_path.parent / "run.json"
        if run_json.is_file():
            try:
                rj = json.loads(run_json.read_text())
                cfg = rj.get("cfg") or {}
                args_m = rj.get("args") or {}
                rows_m = rj.get("rows") or {}
                meta["total_steps"] = int(cfg.get("steps", args_m.get("steps", 600)))
                meta["freeze_lora_steps"] = int(cfg.get("freeze_lora_steps", 0))
                meta["max_passes"] = int(cfg.get("max_train_passes", 4))
                meta["lam_stop"] = float(cfg.get("lam_stop", 0.0))
                meta["val_every"] = int(args_m.get("val_every", cfg.get("val_every", 50)))
                meta["probe_val_every"] = int(args_m.get("probe_val_every", cfg.get("probe_val_every", 25)))
                meta["sup_total"] = int(rows_m.get("sup", 0))
                meta["ret_total"] = int(rows_m.get("ret", 0))
                meta["val_total"] = int(rows_m.get("val", 0))
                meta["coda_adapted"] = list(rj.get("coda_adapted") or [])
            except Exception:
                pass
        for line in log_path.read_text().split("\n"):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            ev = r.get("event")
            if ev == "step" and "dpo_loss" in r:
                meta["is_dpo"] = True
                steps.append({
                    "s": r["step"],
                    "ce": r["dpo_loss"],
                    "ce_w": r["dpo_loss"],
                    "kl": r.get("kl", 0.0),
                    "stop": max(0.0, float(r.get("margin", 0.0))),
                    "p1": float(r.get("acc", 0.0)),
                    "p2": float(r.get("grad_norm", 0.0)),
                    "p3": 0.0,
                    "t": r.get("t_step_s", 0.0),
                    "peak": 118.0,
                })
            elif ev == "step":
                n_rows = int(r.get("rows", 0))
                n_ret = int(r.get("ret_rows", 0))
                n_sup = max(0, n_rows - n_ret)
                meta["sup_seen"] += n_sup
                meta["ret_seen"] += n_ret
                if not r.get("lora_frozen", False):
                    meta["lora_sup_seen"] += n_sup
                ent = r.get("entry") or {}
                p1_d = ent.get("p1") or {}
                p2_d = ent.get("p2") or {}
                p3_d = ent.get("p3") or {}
                steps.append({
                    "s": r["step"],
                    "ce": r.get("ce_unweighted") if r.get("ce_unweighted") is not None else r["ce"],
                    "ce_w": r["ce"],
                    "kl": r["kl"],
                    "stop": r.get("stop", 0.0),
                    "p1": p1_d.get("gs_absmax", 0.0),
                    "p2": p2_d["gs_absmax"] if "gs_absmax" in p2_d else p1_d.get("gm_absmax", 0.0),
                    "p3": p3_d.get("gs_absmax", 0.0),
                    "t": r["t_step_s"],
                    "peak": r["peak_gb"],
                })
            elif ev in ("val", "probe_val"):
                if "nll_t1_control" in r and "nll_by_T_gates0" not in r:
                    r["nll_by_T_gates0"] = {"2": r["nll_t1_control"]}
                if "state_gain_t2" in r and "loop_state_gain_by_T" not in r:
                    r["loop_state_gain_by_T"] = {"2": r["state_gain_t2"]}
                vals.append(r)
        if meta["is_dpo"]:
            if steps and meta["total_steps"] == 600:
                meta["total_steps"] = max(14, steps[-1]["s"])
            meta["max_passes"] = 2
            # Prepend init_ckpt's 48-row Golden-Val as Step 0 so DPO renders a connected Step 0 -> 18 -> 36 curve
            if not any(v.get("step") == 0 for v in vals) and run_json.is_file():
                try:
                    ic = Path((json.loads(run_json.read_text()).get("args") or {}).get("init_ckpt") or "")
                    parent_log = ic.parent.parent / "log.jsonl"
                    if parent_log.is_file():
                        sft_vals = [
                            json.loads(ln) for ln in parent_log.read_text().splitlines()
                            if ln.strip() and '"event": "val"' in ln
                        ]
                        match_v = next((v for v in reversed(sft_vals) if f"step-{int(v.get('step', -1)):06d}" == ic.name), None)
                        if match_v:
                            v0 = dict(match_v)
                            v0["step"] = 0
                            vals.insert(0, v0)
                except Exception:
                    pass
    return {
        "now": time.strftime("%H:%M:%S"),
        "run_name": run_name,
        "available_runs": _available_runs(),
        "meta": meta,
        "steps": steps,
        "vals": vals,
        "v3": _read_v3(),
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/status"):
            qs = parse_qs(urlparse(self.path).query)
            req_run = (qs.get("run") or [None])[0]
            body = json.dumps(read_status(req_run)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            body = HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, format, *args):
        return


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    print("[dashboard] serving http://127.0.0.1:8765/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
