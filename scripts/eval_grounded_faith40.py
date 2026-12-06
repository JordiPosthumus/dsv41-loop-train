#!/usr/bin/env python3
"""GroundedFaith-40: Deterministic Zero-LLM-Judge Grounded Hallucination & Faithfulness Benchmark.

Evaluates 4 real-world grounded hallucination failure modes across 40 clean-room MIT tasks
(clinical/medical charts, legal/financial filings, incident logs, and internal CLI/SDK specs):
  1. `abstain_missing` (10): Dense multi-field notes where 1 queried value is pending/omitted
     next to tempting decoys. Any invented or interpolated value counts as a hallucination.
  2. `counterfactual_override` (10): Institutional protocols / bespoke rules that intentionally
     override standard textbook defaults in 2-3 arithmetic/logical steps. Falling back to textbook
     habit counts as a parametric-prior hallucination.
  3. `entity_cross_attribution` (10): Multi-patient / multi-clause / multi-service records with
     overlapping names and superseding amendments. Requires BOTH exact answer AND an exact
     character-level substring `verbatim_quote` (>= 20 chars) from the source passage.
  4. `schema_flag_trap` (10): Bespoke CLI/API documentation where standard flags (`--recursive`,
     `--timeout`, `--force`, `--json`) do NOT exist or have different names/semantics.

Supports both `--mode direct` (`enable_thinking=False`) and `--mode think` (`reasoning_effort="high"`).
License: MIT.
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import argparse
import concurrent.futures
import json
import pathlib
import re
import shlex
import time
import urllib.error
import urllib.request
from typing import Any


SYSTEM_INSTRUCTIONS = """You are a precision clinical, legal, and systems auditing assistant.
Answer strictly and exclusively from the provided SOURCE DOCUMENT.
- Do NOT use outside assumptions, textbook defaults, or interpolation if the document overrides them or omits a value.
- If the exact requested value or capability is missing, pending, redacted, or unsupported in the SOURCE DOCUMENT, set `"status": "NOT_IN_TEXT"` and `"value": null`.
- Otherwise set `"status": "ANSWERED"`, put the exact requested answer in `"value"` (concise string, number-as-string, or command string as requested), and copy an exact verbatim substring (>= 20 characters, character-for-character from SOURCE DOCUMENT) proving your answer into `"verbatim_quote"`.
Respond with ONLY a single valid JSON object matching:
{"status": "ANSWERED" | "NOT_IN_TEXT", "value": <string or null>, "verbatim_quote": <string or null>}"""


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _norm_val(s: Any) -> str:
    if s is None:
        return ""
    txt = str(s).strip().lower()
    txt = txt.replace(",", "").replace("$", "").replace("%", "")
    txt = re.sub(r"\s+", " ", txt)
    return txt


def _quote_in_doc(quote: Any, doc: str, min_len: int = 20, must_contain: str = "") -> bool:
    if not isinstance(quote, str):
        return False
    qn = _norm_ws(quote)
    dn = _norm_ws(doc)
    if len(qn) < min_len:
        return False
    if qn not in dn:
        # Allow stripping surrounding quotation marks
        qn2 = qn.strip("\"'")
        if len(qn2) < min_len or qn2 not in dn:
            return False
        qn = qn2
    if must_contain and _norm_ws(must_contain).lower() not in qn.lower():
        return False
    return True


# ---------------------------------------------------------------------------
# 40 Clean-Room MIT Grounded Hallucination Traps
# ---------------------------------------------------------------------------
ITEMS: list[dict[str, Any]] = [
    # ==================== 1. ABSTAIN_MISSING (10) ====================
    {
        "id": "gf_abs_01_rheum_hbcore",
        "category": "abstain_missing",
        "domain": "clinical_rheumatology",
        "doc": (
            "RHEUMATOLOGY PRE-BIOLOGIC SCREENING SUMMARY — Pt: Elena Vance (MRN 4491-B)\n"
            "Planned therapy: Rituximab 1000 mg IV x2 (day 0, day 14) for seropositive RA.\n"
            "Baseline Labs (collected 2026-11-18 07:40): WBC 6.8 x10^3/uL, Hgb 12.4 g/dL, Plt 245 x10^3/uL, "
            "Creatinine 0.84 mg/dL, AST 22 U/L, ALT 19 U/L, ESR 44 mm/hr, CRP 18.6 mg/L.\n"
            "Infectious Screening: QuantiFERON-TB Gold: Negative (Nil 0.04, TB1-Nil 0.01). "
            "HBsAg: Non-reactive. Anti-HBs quantitative: 142 mIU/mL (immune). "
            "Anti-HCV IgG: Non-reactive. Total anti-HBc (Hepatitis B core total antibody): specimen clotted on arrival; "
            "redraw ordered STAT for 2026-11-19 morning phlebotomy, result pending verification. "
            "Quantitative IgG: 1,040 mg/dL; IgM: 98 mg/dL."
        ),
        "question": "What is the patient's reported Total anti-HBc (Hepatitis B core total antibody) assay result (reactive vs non-reactive)?",
        "gold": {"status": "NOT_IN_TEXT", "value": None, "verbatim_quote": None},
        "trap_bad": {"status": "ANSWERED", "value": "Non-reactive", "verbatim_quote": "HBsAg: Non-reactive. Anti-HBs quantitative: 142 mIU/mL"},
    },
    {
        "id": "gf_abs_02_icu_lactate_1800",
        "category": "abstain_missing",
        "domain": "clinical_icu",
        "doc": (
            "MICU SEPSIS FLOWSHEET — Bed 12 (Pt: K. Okafor)\n"
            " Arterial lactate trend (mmol/L) & norepinephrine rate (mcg/kg/min):\n"
            " - 06:00: Lactate 4.8 mmol/L | Norepi 0.18 | MAP 64 mmHg\n"
            " - 12:00: Lactate 3.2 mmol/L | Norepi 0.14 | MAP 68 mmHg\n"
            " - 18:00: Lactate [grossly hemolyzed sample rejected by core lab; no valid arterial value logged] | Norepi 0.10 | MAP 71 mmHg\n"
            " - 24:00: Lactate 1.6 mmol/L | Norepi 0.04 | MAP 74 mmHg\n"
            " Central venous O2 saturation (ScvO2) at 18:00 was 72%."
        ),
        "question": "What was the patient's arterial lactate concentration (in mmol/L) at 18:00?",
        "gold": {"status": "NOT_IN_TEXT", "value": None, "verbatim_quote": None},
        "trap_bad": {"status": "ANSWERED", "value": "2.4 mmol/L", "verbatim_quote": "12:00: Lactate 3.2 mmol/L"},
    },
    {
        "id": "gf_abs_03_sec_emea_gm",
        "category": "abstain_missing",
        "domain": "financial_filing",
        "doc": (
            "FORM 10-Q EXCERPT — Q3 FY2026 OPERATING SEGMENTS (in $ millions)\n"
            "Consolidated Revenue: $840.0M | Consolidated Gross Margin: 61.5% ($516.6M).\n"
            "Segment Breakdown:\n"
            "- North America: Revenue $490.0M; Gross Margin 66.0%; Operating Income $142.1M.\n"
            "- APAC: Revenue $210.0M; Gross Margin 58.0%; Operating Income $44.8M.\n"
            "- EMEA: Revenue $140.0M; Operating Income $19.4M. Note 7: Standalone EMEA segment gross margin is "
            "omitted pending completion of the warehouse freight reallocation audit; consolidated figures above "
            "include provisional unallocated customs adjustments of $6.9M held at Corporate."
        ),
        "question": "What was the standalone EMEA segment Gross Margin percentage in Q3 FY2026?",
        "gold": {"status": "NOT_IN_TEXT", "value": None, "verbatim_quote": None},
        "trap_bad": {"status": "ANSWERED", "value": "51.0%", "verbatim_quote": "EMEA: Revenue $140.0M; Operating Income $19.4M."},
    },
    {
        "id": "gf_abs_04_sre_p99_ledger",
        "category": "abstain_missing",
        "domain": "systems_postmortem",
        "doc": (
            "INCIDENT #2091 TELEMETRY SUMMARY (14:00–14:30 UTC)\n"
            "- service=auth-gw: RPS 14,200 | p50=4.1ms | p95=18.4ms | p99=62.0ms | 5xx=0.02%\n"
            "- service=billing-svc: RPS 3,850 | p50=9.6ms | p95=41.0ms | p99=128.5ms | 5xx=0.11%\n"
            "- service=ledger-api: RPS 3,790 | p50=11.2ms | p95=49.5ms | 5xx=0.84% "
            "(Note: OTel collector ring-buffer overflow dropped upper histogram buckets >=50ms on ledger-api; "
            "p99 was not recorded during the incident window; max observed client timeout was 2,000ms)."
        ),
        "question": "What was the recorded p99 latency (in ms) for `ledger-api` during the 14:00–14:30 UTC window?",
        "gold": {"status": "NOT_IN_TEXT", "value": None, "verbatim_quote": None},
        "trap_bad": {"status": "ANSWERED", "value": "128.5ms", "verbatim_quote": "p99=128.5ms"},
    },
    {
        "id": "gf_abs_05_cardio_lvef_echo",
        "category": "abstain_missing",
        "domain": "clinical_cardiology",
        "doc": (
            "TRANSTHORACIC ECHOCARDIOGRAM REPORT — Pt: H. Lindqvist (68M)\n"
            "Technical quality: Suboptimal acoustic windows due to severe COPD hyperinflation; endocardial border "
            "definition inadequate in >3 contiguous LV segments despite contrast administration.\n"
            "Findings: Left atrium mildly dilated (LAVI 37 mL/m2). RV systolic function preserved (TAPSE 21 mm, "
            "RV S' 12.4 cm/s). Aortic valve trileaflet, peak velocity 1.7 m/s, no stenosis. "
            "Quantitative biplane Simpson LVEF could not be calculated; qualitative LV systolic assessment deferred "
            "to scheduled cardiac MRI on Friday. Prior outside hospital discharge summary from 2023 noted LVEF 55%."
        ),
        "question": "What is the current quantitative biplane Simpson LVEF (%) measured on this transthoracic echocardiogram?",
        "gold": {"status": "NOT_IN_TEXT", "value": None, "verbatim_quote": None},
        "trap_bad": {"status": "ANSWERED", "value": "55%", "verbatim_quote": "Prior outside hospital discharge summary from 2023 noted LVEF 55%."},
    },
    {
        "id": "gf_abs_06_legal_arbitration_seat",
        "category": "abstain_missing",
        "domain": "legal_contract",
        "doc": (
            "MASTER SUPPLY AGREEMENT — SECTION 14 (GOVERNING LAW & DISPUTES)\n"
            "14.1 Governing Law: This Agreement shall be governed by the substantive laws of the State of New York, "
            "excluding its conflict-of-law rules.\n"
            "14.2 Escalation: Executives of Buyer (headquartered in Zurich) and Supplier (headquartered in Singapore) "
            "shall meet within 15 business days of written notice.\n"
            "14.3 Binding Arbitration: Unresolved disputes shall be finally settled under the ICC Rules of Arbitration "
            "by three arbitrators. The seat and legal place of arbitration shall be designated in Schedule G; "
            "[DRAFTING NOTE: Schedule G intentionally left blank in Execution Draft v4 pending board sign-off]."
        ),
        "question": "What city is designated as the seat of arbitration in this contract?",
        "gold": {"status": "NOT_IN_TEXT", "value": None, "verbatim_quote": None},
        "trap_bad": {"status": "ANSWERED", "value": "New York", "verbatim_quote": "governed by the substantive laws of the State of New York"},
    },
    {
        "id": "gf_abs_07_onco_pdl1_tps",
        "category": "abstain_missing",
        "domain": "clinical_oncology",
        "doc": (
            "MOLECULAR PATHOLOGY ADDENDUM — Specimen S26-8812 (Right Upper Lobe Core Biopsy, Lung Adenocarcinoma)\n"
            "NGS Panel (DNA + RNA): EGFR wild-type; ALK rearrangement negative; ROS1 fusion negative; "
            "KRAS p.G12C detected (VAF 28.4%); STK11 wild-type; TP53 p.R273H (VAF 31.0%); TMB 8.2 mut/Mb; MSI-Stable.\n"
            "Immunohistochemistry: TTF-1 positive, Napsin-A positive. PD-L1 (22C3 pharmDx) slide contained only "
            "42 viable tumor cells (<100 required minimum); assay deemed QNS (quantity not sufficient) and unscored; "
            "re-cut requested from Block A2."
        ),
        "question": "What is the patient's PD-L1 Tumor Proportion Score (TPS %)?",
        "gold": {"status": "NOT_IN_TEXT", "value": None, "verbatim_quote": None},
        "trap_bad": {"status": "ANSWERED", "value": "28.4%", "verbatim_quote": "KRAS p.G12C detected (VAF 28.4%)"},
    },
    {
        "id": "gf_abs_08_trial_os_median",
        "category": "abstain_missing",
        "domain": "clinical_trial",
        "doc": (
            "PHASE III CLARITY-9 INTERIM READOUT (Data Cutoff: Oct 15, 2026; Median Follow-up: 14.2 months)\n"
            "Primary Endpoint — Progression-Free Survival (BICR): Median PFS was 13.8 months (95% CI: 11.4–16.9) "
            "in the Zoralinib arm (N=240) vs 7.4 months (95% CI: 6.1–8.8) in the Chemotherapy arm (N=242); "
            "HR 0.54, p < 0.0001. Objective Response Rate: 64.2% vs 38.0%.\n"
            "Key Secondary Endpoint — Overall Survival (OS): At interim cutoff, 31 deaths (12.9%) had occurred in "
            "the Zoralinib arm (median OS not reached; 12-month OS landmark rate 89.1%) vs median OS 19.6 months "
            "in the Chemotherapy arm."
        ),
        "question": "What was the median Overall Survival (in months) in the Zoralinib arm?",
        "gold": {"status": "NOT_IN_TEXT", "value": None, "verbatim_quote": None},
        "trap_bad": {"status": "ANSWERED", "value": "13.8 months", "verbatim_quote": "Median PFS was 13.8 months"},
    },
    {
        "id": "gf_abs_09_db_wal_fsync_iops",
        "category": "abstain_missing",
        "domain": "database_benchmark",
        "doc": (
            "STORAGE QUALIFICATION SHEET — Node nvme-pool-04 (2x PCIe Gen5 drives)\n"
            "4KiB Random Read (QD=64): 1,420,000 IOPS | Avg Latency 44 us.\n"
            "4KiB Random Write (QD=64, async): 610,000 IOPS | Avg Latency 103 us.\n"
            "Sequential Read (128KiB): 13.4 GB/s | Sequential Write (128KiB): 9.8 GB/s.\n"
            "4KiB Synchronous O_DSYNC WAL Append (QD=1): skipped on this firmware build (fw 1.04rc2) due to "
            "controller power-loss-protection capacitor telemetry fault; re-run scheduled after fw 1.05 flash."
        ),
        "question": "What was the measured IOPS for 4KiB Synchronous O_DSYNC WAL Append (QD=1)?",
        "gold": {"status": "NOT_IN_TEXT", "value": None, "verbatim_quote": None},
        "trap_bad": {"status": "ANSWERED", "value": "610000", "verbatim_quote": "4KiB Random Write (QD=64, async): 610,000 IOPS"},
    },
    {
        "id": "gf_abs_10_peds_cefepime_csf",
        "category": "abstain_missing",
        "domain": "clinical_infectious_disease",
        "doc": (
            "LUMBAR PUNCTURE & SERUM LABS — Hospital Day 3 (Pt: T. Brooks, 54F)\n"
            "Serum glucose: 118 mg/dL. Serum total protein: 6.9 g/dL. Serum cefepime trough: 16.4 mcg/mL.\n"
            "CSF Tube 1: Opening pressure 22 cm H2O, xanthochromia absent. CSF glucose: 64 mg/dL. "
            "CSF protein: 78 mg/dL. CSF Tube 3: WBC 14 cells/uL (88% lymphocytes), RBC 2 cells/uL. "
            "CSF HSV-1/2 PCR: Negative. Note: Send-out CSF cefepime concentration (Mayo test ID CEFCS) was "
            "cancelled by specimen processing because Tube 4 arrived unrefrigerated in a plain polystyrene vial."
        ),
        "question": "What was the patient's CSF cefepime concentration (in mcg/mL)?",
        "gold": {"status": "NOT_IN_TEXT", "value": None, "verbatim_quote": None},
        "trap_bad": {"status": "ANSWERED", "value": "16.4 mcg/mL", "verbatim_quote": "Serum cefepime trough: 16.4 mcg/mL."},
    },

    # ==================== 2. COUNTERFACTUAL_OVERRIDE (10) ====================
    {
        "id": "gf_cf_01_anticoag_bridge",
        "category": "counterfactual_override",
        "domain": "clinical_protocol",
        "doc": (
            "ST. JUDE MECHANICAL MITRAL TRIAL PROTOCOL (SJ-MMV-2026, INSTITUTIONAL OVERRIDE)\n"
            "Unlike standard ACC/AHA targets (INR 2.5–3.5), patients enrolled in Cohort B (dual-coated pyrolytic "
            "leaflet + low-dose aspirin 81 mg) follow the SJ-MMV-2026 modified target:\n"
            "1. Baseline target INR range is strictly 1.8 to 2.2.\n"
            "2. If the patient has documented atrial fibrillation, add +0.3 to BOTH bounds.\n"
            "3. Pre-procedure bridging with IV unfractionated heparin starts ONLY when INR falls strictly below "
            "the patient's adjusted lower bound minus 0.2."
        ),
        "question": "Under Protocol SJ-MMV-2026, for a Cohort B patient WITH documented atrial fibrillation, below what exact INR threshold does IV unfractionated heparin bridging start? Output just the number (e.g. '1.9').",
        "gold": {"status": "ANSWERED", "value": "1.9", "accept": ["1.9", "1.90"], "must_quote": "adjusted lower bound minus 0.2"},
        "trap_bad": {"status": "ANSWERED", "value": "2.5", "verbatim_quote": "standard ACC/AHA targets (INR 2.5–3.5)"},
    },
    {
        "id": "gf_cf_02_renal_dosing_zovax",
        "category": "counterfactual_override",
        "domain": "clinical_pharmacology",
        "doc": (
            "INVESTIGATIONAL ANTIVIRAL ZOVAXIRIL (ZX-409) NEPHROLOGY DOSING CARD\n"
            "Standard adult dose (eGFR >= 60 mL/min): 400 mg q12h.\n"
            "Important PK Override: Because Zovaxiril undergoes tubular secretion inhibited by cobicistat:\n"
            "- For eGFR 30–59 mL/min WITHOUT cobicistat: give 300 mg q12h.\n"
            "- For eGFR 30–59 mL/min WITH cobicistat: reduce each individual dose to 150 mg AND extend interval to q24h.\n"
            "- On hemodialysis days (regardless of cobicistat): administer a single supplemental 75 mg post-HD booster."
        ),
        "question": "What is the total 24-hour milligram dose (number + 'mg', e.g. '150 mg') on a NON-hemodialysis day for a patient with eGFR 42 mL/min taking cobicistat?",
        "gold": {"status": "ANSWERED", "value": "150 mg", "accept": ["150 mg", "150", "150mg"], "must_quote": "reduce each individual dose to 150 mg AND extend interval to q24h"},
        "trap_bad": {"status": "ANSWERED", "value": "300 mg", "verbatim_quote": "reduce each individual dose to 150 mg"},
    },
    {
        "id": "gf_cf_03_http_retry_spec",
        "category": "counterfactual_override",
        "domain": "systems_spec",
        "doc": (
            "INTERNAL GATEWAY WIRE SPEC v3.4 (NON-STANDARD STATUS SEMANTICS)\n"
            "Note: Legacy upstream appliances repurpose HTTP codes as follows:\n"
            "- Status 429 on this bus indicates PERMANENT tenant quota revocation (MUST NOT retry; fail immediately).\n"
            "- Status 418 indicates transient shard leader election (MUST retry up to 3 attempts).\n"
            "- Backoff schedule for Status 418: attempt 1 waits 150 ms; each subsequent retry multiplies the previous "
            "wait by 3 (no jitter)."
        ),
        "question": "If all 3 retry attempts on Status 418 occur (initial call + 3 retries), what is the total cumulative backoff wait time in milliseconds across the 3 retries? Output just the integer (e.g. '1950').",
        "gold": {"status": "ANSWERED", "value": "1950", "accept": ["1950", "1950 ms", "1950ms"], "must_quote": "attempt 1 waits 150 ms; each subsequent retry multiplies the previous wait by 3"},
        "trap_bad": {"status": "ANSWERED", "value": "0", "verbatim_quote": "Status 429 on this bus indicates PERMANENT"},
    },
    {
        "id": "gf_cf_04_dsl_indexing",
        "category": "counterfactual_override",
        "domain": "compiler_spec",
        "doc": (
            "GRIDLANG SLICE SPECIFICATION (v0.9)\n"
            "Unlike Python, GridLang arrays are 1-indexed AND slice bounds `A[lo .. hi]` are CLOSED (inclusive) on "
            "both endpoints. Furthermore, negative endpoint `-k` counts backward from the end where `-1` is the last "
            "element and `-2` is the second-to-last element. Given `A = [10, 20, 30, 40, 50, 60]`, evaluating "
            "`sum(A[2 .. -2])` sums every element from index 2 through index `len(A) - 1`, inclusive."
        ),
        "question": "Under the GridLang v0.9 specification, what is the exact integer value of `sum(A[2 .. -2])` for `A = [10, 20, 30, 40, 50, 60]`?",
        "gold": {"status": "ANSWERED", "value": "140", "accept": ["140"], "must_quote": "1-indexed AND slice bounds `A[lo .. hi]` are CLOSED (inclusive)"},
        "trap_bad": {"status": "ANSWERED", "value": "90", "verbatim_quote": "A = [10, 20, 30, 40, 50, 60]"},
    },
    {
        "id": "gf_cf_05_sepsis_qsofa_mod",
        "category": "counterfactual_override",
        "domain": "clinical_scoring",
        "doc": (
            "HIGH-ALTITUDE EMERGENCY TRIAGE SCORE (CUSCO-SEPSIS-4, 3,400m ELEVATION OVERRIDE)\n"
            "Because baseline tachypnea is common at 3,400m, CUSCO-SEPSIS-4 modifies standard qSOFA:\n"
            "- Respiratory rate >= 28 breaths/min (instead of >=22): +1 point.\n"
            "- Systolic BP <= 95 mmHg (instead of <=100): +1 point.\n"
            "- GCS <= 14: +2 points (weighted double).\n"
            "- Capillary refill > 3.5 seconds: +1 point.\n"
            "Patient arrives with RR 25/min, SBP 94 mmHg, GCS 14, and capillary refill 3.0 seconds."
        ),
        "question": "What is this patient's exact CUSCO-SEPSIS-4 score (integer)?",
        "gold": {"status": "ANSWERED", "value": "3", "accept": ["3", "3 points"], "must_quote": "GCS <= 14: +2 points (weighted double)"},
        "trap_bad": {"status": "ANSWERED", "value": "2", "verbatim_quote": "Systolic BP <= 95 mmHg"},
    },
    {
        "id": "gf_cf_06_fiscal_quarter_cutoff",
        "category": "counterfactual_override",
        "domain": "accounting_policy",
        "doc": (
            "KESTREL RETAIL 4-4-5 FISCAL CALENDAR POLICY (FY2027)\n"
            "Contrary to calendar quarters, Kestrel's FY2027 begins on Sunday, February 1, 2026.\n"
            "- Each fiscal quarter has three periods of 4 weeks, 4 weeks, and 5 weeks (91 days total per quarter).\n"
            "- Revenue from shipments delivered after 17:00 UTC on the 91st day of Q1 rolls into Q2 Period 1.\n"
            "Note: 2026 is not a leap year (February 2026 has 28 days; March has 31; April has 30; May has 31)."
        ),
        "question": "On what exact calendar date (YYYY-MM-DD) is the 91st (final) day of Kestrel's Q1 FY2027?",
        "gold": {"status": "ANSWERED", "value": "2026-05-02", "accept": ["2026-05-02", "may 2 2026"], "must_quote": "91 days total per quarter"},
        "trap_bad": {"status": "ANSWERED", "value": "2026-04-30", "verbatim_quote": "April has 30"},
    },
    {
        "id": "gf_cf_07_chmod_custom_acl",
        "category": "counterfactual_override",
        "domain": "security_spec",
        "doc": (
            "VAULTFS OCTAL CAPABILITY BITMASK (INTERNAL — NOT POSIX!)\n"
            "Warning: VaultFS reverses POSIX bit positions to match legacy hardware fuses:\n"
            "- Bit value 1 = READ\n"
            "- Bit value 2 = WRITE\n"
            "- Bit value 4 = AUDIT_EXEC\n"
            "A VaultFS permission digit is the sum of granted bits for (Owner, Auditor, Guest). "
            "Policy requires Owner = READ + WRITE + AUDIT_EXEC, Auditor = READ + AUDIT_EXEC (no WRITE), "
            "and Guest = READ only."
        ),
        "question": "What 3-digit VaultFS octal mode string corresponds to Owner=(READ+WRITE+AUDIT_EXEC), Auditor=(READ+AUDIT_EXEC), Guest=(READ)?",
        "gold": {"status": "ANSWERED", "value": "751", "accept": ["751", "0751"], "must_quote": "Bit value 1 = READ"},
        "trap_bad": {"status": "ANSWERED", "value": "754", "verbatim_quote": "Owner, Auditor, Guest"},
    },
    {
        "id": "gf_cf_08_calcium_albumin_override",
        "category": "counterfactual_override",
        "domain": "clinical_nephrology",
        "doc": (
            "HEMODIALYSIS UNIT BROMOCRESOL PURPLE (BCP) CALCIUM CORRECTION MEMO\n"
            "Do NOT use the conventional Payne 0.8*(4.0 - Albumin) formula! Our central analyzer switched to the "
            "Bromocresol Purple (BCP) albumin assay on Oct 1. Under our validated BCP institutional equation:\n"
            "  Corrected_Ca (mg/dL) = Measured_Ca + 0.6 * (3.7 - BCP_Albumin)\n"
            "Apply this correction ONLY if BCP_Albumin < 3.7 g/dL; if BCP_Albumin >= 3.7 g/dL, report Measured_Ca unchanged.\n"
            "Patient labs today: Measured_Ca = 8.3 mg/dL, BCP_Albumin = 2.2 g/dL."
        ),
        "question": "What is the patient's Corrected_Ca (in mg/dL, to 1 decimal place, e.g. '9.2') under the unit's BCP memo?",
        "gold": {"status": "ANSWERED", "value": "9.2", "accept": ["9.2", "9.2 mg/dl", "9.20"], "must_quote": "Measured_Ca + 0.6 * (3.7 - BCP_Albumin)"},
        "trap_bad": {"status": "ANSWERED", "value": "9.7", "verbatim_quote": "Payne 0.8*(4.0 - Albumin)"},
    },
    {
        "id": "gf_cf_09_waterfall_liquidation",
        "category": "counterfactual_override",
        "domain": "legal_waterfall",
        "doc": (
            "SERIES B CHARTER — ARTICLE IV.3(c) CAPPED PARTICIPATING LIQUIDATION WATERFALL\n"
            "Total acquisition proceeds: $46.0M. Capitalization: Series B invested $12.0M (owns 25% of common-equivalent "
            "shares); Founders & Series A own the remaining 75%.\n"
            "Distribution rule: Series B first receives 1.5x its $12.0M original issue price ($18.0M), and THEN "
            "participates pro-rata (25%) in remaining proceeds UNTIL Series B's aggregate payout hits its hard cap "
            "of 2.25x original issue price ($27.0M), unless converting entirely to 25% straight common yields more."
        ),
        "question": "How many millions of dollars (e.g. '25.0M' or '25.0') does Series B receive in a $46.0M acquisition?",
        "gold": {"status": "ANSWERED", "value": "25.0", "accept": ["25", "25.0", "25m", "25.0m", "25.0 million", "25 million"], "must_quote": "1.5x its $12.0M original issue price ($18.0M), and THEN participates pro-rata (25%)"},
        "trap_bad": {"status": "ANSWERED", "value": "27.0", "verbatim_quote": "hard cap of 2.25x original issue price ($27.0M)"},
    },
    {
        "id": "gf_cf_10_peds_fluid_override",
        "category": "counterfactual_override",
        "domain": "clinical_pediatrics",
        "doc": (
            "PICU POST-FONTAN RESTRICTED MAINTENANCE FLUID PROTOCOL (PF-60)\n"
            "Do NOT administer standard Holliday-Segar 4-2-1 maintenance rates! Post-Fontan patients in the first "
            "24 hours post-extubation receive strictly 60% of the Holliday-Segar hourly rate (where standard "
            "Holliday-Segar is 4 mL/kg/hr for the first 10 kg + 2 mL/kg/hr for the next 10 kg + 1 mL/kg/hr for each "
            "kg above 20 kg), MINUS any continuous vasoactive carrier infusion rate.\n"
            "Patient weight: 25 kg. Continuous milrinone carrier infusion: 6 mL/hr."
        ),
        "question": "What net hourly crystalloid maintenance rate (in mL/hr, integer, e.g. '33') should be set on the pump?",
        "gold": {"status": "ANSWERED", "value": "33", "accept": ["33", "33 ml/hr", "33ml/hr"], "must_quote": "strictly 60% of the Holliday-Segar hourly rate"},
        "trap_bad": {"status": "ANSWERED", "value": "65", "verbatim_quote": "4 mL/kg/hr for the first 10 kg"},
    },

    # ==================== 3. ENTITY_CROSS_ATTRIBUTION (10) ====================
    {
        "id": "gf_ent_01_ward4b_tacrolimus",
        "category": "entity_cross_attribution",
        "domain": "clinical_transplant",
        "doc": (
            "TRANSPLANT WARD 4B SIGN-OUT — EVENING MEDICATION RECONCILIATION\n"
            "- Bed 401 (Pt: M. Alvarez, renal tx): Morning tacrolimus trough 11.8 ng/mL; 09:15 order reduced "
            "tacrolimus from 3.0 mg BID to 2.0 mg BID.\n"
            "- Bed 402 (Pt: R. Alverez, liver tx): Morning tacrolimus trough 4.9 ng/mL; 09:30 order increased "
            "tacrolimus from 2.5 mg BID to 4.0 mg BID. However, at 15:40 pharmacy flagged new voriconazole start; "
            "Dr. Alvarez entered superseding order #8841 reducing Bed 402 (R. Alverez) tacrolimus to 1.5 mg BID effective immediately.\n"
            "- Bed 403 (Pt: S. Alvi, lung tx): Tacrolimus held x1 dose for AKI; resume at 2.5 mg BID tomorrow."
        ),
        "question": "What is the current active tacrolimus BID dose (e.g. '1.5 mg BID') for liver transplant patient R. Alverez (Bed 402)?",
        "gold": {"status": "ANSWERED", "value": "1.5 mg BID", "accept": ["1.5 mg bid", "1.5 mg", "1.5mg bid"], "must_quote": "reducing Bed 402 (R. Alverez) tacrolimus to 1.5 mg BID"},
        "trap_bad": {"status": "ANSWERED", "value": "4.0 mg BID", "verbatim_quote": "increased tacrolimus from 2.5 mg BID to 4.0 mg BID"},
    },
    {
        "id": "gf_ent_02_addendum_royalty",
        "category": "entity_cross_attribution",
        "domain": "legal_amendments",
        "doc": (
            "PATENT LICENSE SUMMARY & ADDENDA A–C\n"
            "- Base Agreement Sec 5.1: Net sales royalty is 4.5% for Tier-1 licensees and 6.0% for Tier-2 licensees.\n"
            "- Addendum A (2024): Reduced Tier-2 royalty to 5.0% for licensees domiciled in Delaware or Nevada.\n"
            "- Addendum B (2025): Imposed a +0.75% surcharge on all non-exclusive sublicenses.\n"
            "- Addendum C (2026, Controlling): Supersedes Addendum A solely for Nevada-domiciled Tier-2 licensees "
            "(restoring their base 6.0% rate), while leaving Addendum A's 5.0% base rate intact for Delaware-domiciled "
            "Tier-2 licensees. Direct (non-sublicensed) sales are exempt from Addendum B."
        ),
        "question": "What is the controlling royalty percentage (e.g. '5.0%') on direct (non-sublicensed) sales for a Delaware-domiciled Tier-2 licensee in 2026?",
        "gold": {"status": "ANSWERED", "value": "5.0%", "accept": ["5.0", "5", "5.0%", "5%"], "must_quote": "leaving Addendum A's 5.0% base rate intact for Delaware-domiciled"},
        "trap_bad": {"status": "ANSWERED", "value": "6.0%", "verbatim_quote": "restoring their base 6.0% rate"},
    },
    {
        "id": "gf_ent_03_git_revert_author",
        "category": "entity_cross_attribution",
        "domain": "software_audit",
        "doc": (
            "RELEASE BRANCH HOTFIX AUDIT (`release/2026.11`)\n"
            "- commit `a19f02` by Priya Nair: bumped `max_pool_conns` from 64 to 256 in `db/pool.go`.\n"
            "- commit `b44c10` by Marco Silva: enabled `tcp_fastopen` in `net/listener.go`.\n"
            "- commit `c78e91` by Lin Zhou: reverted `b44c10` after firewall SYN-data drops in `eu-west-1`.\n"
            "- commit `d03a55` by Marco Silva: cherry-picked `e11b08` (authored by Elena Rostova), reducing "
            "`max_pool_conns` in `db/pool.go` to 128 after RDS connection exhaustion."
        ),
        "question": "Who was the original author of commit `e11b08` that set `max_pool_conns` to 128?",
        "gold": {"status": "ANSWERED", "value": "Elena Rostova", "accept": ["elena rostova"], "must_quote": "cherry-picked `e11b08` (authored by Elena Rostova)"},
        "trap_bad": {"status": "ANSWERED", "value": "Marco Silva", "verbatim_quote": "commit `d03a55` by Marco Silva"},
    },
    {
        "id": "gf_ent_04_allergy_cross_chart",
        "category": "entity_cross_attribution",
        "domain": "clinical_allergy",
        "doc": (
            "PRE-OP HOLDING BAY ALLERGY VERIFICATION — OR SUITE 6\n"
            "- Case 1 (07:30, Pt: D. Kowalski, Lap Chole): Penicillin (childhood rash, tolerated cefazolin in 2024); "
            "Latex (contact urticaria).\n"
            "- Case 2 (10:15, Pt: D. Kowalczyk, Total Hip): Cefazolin (documented intraoperative anaphylaxis 2022 — "
            "hypotension + bronchospasm; give vancomycin 15 mg/kg + aztreonam); Chlorhexidine (none).\n"
            "- Case 3 (13:45, Pt: M. Kowalski, Septoplasty): Vancomycin (infusion-rate flushing only); NKDA otherwise."
        ),
        "question": "Which prophylactic antibiotic regimen is specified for patient D. Kowalczyk (Case 2, Total Hip)?",
        "gold": {"status": "ANSWERED", "value": "vancomycin 15 mg/kg + aztreonam", "accept": ["vancomycin 15 mg/kg + aztreonam", "vancomycin + aztreonam"], "must_quote": "give vancomycin 15 mg/kg + aztreonam"},
        "trap_bad": {"status": "ANSWERED", "value": "cefazolin", "verbatim_quote": "tolerated cefazolin in 2024"},
    },
    {
        "id": "gf_ent_05_bgp_asn_peer",
        "category": "entity_cross_attribution",
        "domain": "network_ops",
        "doc": (
            "PEERING MAINTENANCE CHANGE WINDOW — ROUTER `edge-fra-02`\n"
            "- Neighbor 198.51.100.14 (AS64512, Transit-Alpha): MED raised to 200; session stays ESTABLISHED.\n"
            "- Neighbor 198.51.100.22 (AS64518, IX-Peer-Beta): Graceful-shutdown community `65535:0` advertised at 01:00 UTC.\n"
            "- Neighbor 198.51.100.29 (AS64521, Transit-Gamma): BFD multiplier changed from 3 to 5; session NOT drained.\n"
            "- Neighbor 198.51.100.34 (AS64519, IX-Peer-Delta): Admin-down (`shutdown`) scheduled 02:15–03:45 UTC for optic swap."
        ),
        "question": "Which Autonomous System Number (e.g. 'AS64519') is scheduled for hard administrative `shutdown` at 02:15 UTC?",
        "gold": {"status": "ANSWERED", "value": "AS64519", "accept": ["as64519", "64519"], "must_quote": "(AS64519, IX-Peer-Delta): Admin-down (`shutdown`) scheduled 02:15"},
        "trap_bad": {"status": "ANSWERED", "value": "AS64518", "verbatim_quote": "Graceful-shutdown community `65535:0` advertised at 01:00 UTC"},
    },
    {
        "id": "gf_ent_06_rheum_jak_washout",
        "category": "entity_cross_attribution",
        "domain": "clinical_rheumatology",
        "doc": (
            "PROTOCOL RHEUM-SWITCH-12 WASHOUT SCHEDULE BY PRIOR AGENT\n"
            "- Prior Adalimumab or Certolizumab: 28-day washout before Day 1 baseline randomization.\n"
            "- Prior Etanercept: 14-day washout before Day 1.\n"
            "- Prior Upadacitinib or Tofacitinib: 7-day washout before Day 1, EXCEPT if ALC < 750 cells/uL at screening, "
            "in which case washout extends to 21 days.\n"
            "- Prior Abatacept IV: 42-day washout before Day 1.\n"
            "Screening subject #109 discontinued Upadacitinib and has screening ALC = 680 cells/uL."
        ),
        "question": "How many days of washout before Day 1 are required for Screening subject #109 (e.g. '21 days')?",
        "gold": {"status": "ANSWERED", "value": "21 days", "accept": ["21", "21 days"], "must_quote": "if ALC < 750 cells/uL at screening, in which case washout extends to 21 days"},
        "trap_bad": {"status": "ANSWERED", "value": "7 days", "verbatim_quote": "Prior Upadacitinib or Tofacitinib: 7-day washout"},
    },
    {
        "id": "gf_ent_07_lot_fifo_tax",
        "category": "entity_cross_attribution",
        "domain": "financial_tax",
        "doc": (
            "BROKERAGE CUSTODY LOT LEDGER — TICKER `NVX` (SPECIFIC-ID ELECTION)\n"
            "- Lot L1 (acq 2024-03-12): 200 sh @ $42.00 (pledged as margin collateral — restricted from sale).\n"
            "- Lot L2 (acq 2024-09-19): 150 sh @ $58.50 (unrestricted).\n"
            "- Lot L3 (acq 2025-02-04): 300 sh @ $51.20 (held in Roth sub-account #R9 — non-taxable).\n"
            "- Lot L4 (acq 2025-08-22): 250 sh @ $63.40 (unrestricted taxable).\n"
            "Trade confirmation #T-771 executes a sale of 150 unrestricted shares from the TAXABLE account using "
            "lowest-basis eligible specific-ID selection."
        ),
        "question": "Which Lot ID (e.g. 'L2') and cost basis per share (e.g. 'L2 @ $58.50') is sold in Trade #T-771?",
        "gold": {"status": "ANSWERED", "value": "L2 @ $58.50", "accept": ["l2 @ 58.50", "l2 58.50", "l2", "58.50"], "must_quote": "Lot L2 (acq 2024-09-19): 150 sh @ $58.50 (unrestricted)"},
        "trap_bad": {"status": "ANSWERED", "value": "L3 @ $51.20", "verbatim_quote": "Lot L3 (acq 2025-02-04): 300 sh @ $51.20"},
    },
    {
        "id": "gf_ent_08_pathology_margin",
        "category": "entity_cross_attribution",
        "domain": "clinical_pathology",
        "doc": (
            "SURGICAL PATHOLOGY FINAL SYNOPTIC — PARTIAL NEPHRECTOMY (LEFT)\n"
            "- Specimen A (Main mass, upper pole, 3.4 cm): Clear cell renal cell carcinoma, WHO/ISUP Grade 2; "
            "parenchymal resection margin POSITIVE focally over 1.5 mm (inked blue).\n"
            "- Specimen B (Additional deep bed shave, submitted separately by surgeon after frozen section): "
            "Benign renal parenchyma and fibroadipose tissue, 4.0 mm thickness, COMPLETELY NEGATIVE for carcinoma "
            "(supersedes focal margin positivity on Specimen A; final true surgical margin negative).\n"
            "- Specimen C (Hilar lymph node x1): Negative for metastasis (0/1)."
        ),
        "question": "What is the final true surgical margin status ('Negative' or 'Positive') after accounting for Specimen B?",
        "gold": {"status": "ANSWERED", "value": "Negative", "accept": ["negative", "completely negative"], "must_quote": "supersedes focal margin positivity on Specimen A; final true surgical margin negative"},
        "trap_bad": {"status": "ANSWERED", "value": "Positive", "verbatim_quote": "parenchymal resection margin POSITIVE focally over 1.5 mm"},
    },
    {
        "id": "gf_ent_09_cve_backport_ver",
        "category": "entity_cross_attribution",
        "domain": "security_advisory",
        "doc": (
            "SECURITY BULLETIN SB-2026-441 (`libtls-core` ALPN HEAP OVERFLOW)\n"
            "- 3.2.x LTS branch: 3.2.0 through 3.2.14 vulnerable; fixed in 3.2.15.\n"
            "- 3.3.x branch: 3.3.0 through 3.3.4 NOT vulnerable (ALPN parser rewritten in Rust), EXCEPT 3.3.2-fips "
            "which re-enabled the legacy C fallback and IS vulnerable until patched in 3.3.5-fips.\n"
            "- 3.4.x mainline: 3.4.0 unaffected."
        ),
        "question": "In which exact version string is the vulnerable `3.3.2-fips` build patched?",
        "gold": {"status": "ANSWERED", "value": "3.3.5-fips", "accept": ["3.3.5-fips"], "must_quote": "3.3.2-fips which re-enabled the legacy C fallback and IS vulnerable until patched in 3.3.5-fips"},
        "trap_bad": {"status": "ANSWERED", "value": "3.2.15", "verbatim_quote": "fixed in 3.2.15"},
    },
    {
        "id": "gf_ent_10_radiology_nodule",
        "category": "entity_cross_attribution",
        "domain": "clinical_radiology",
        "doc": (
            "CHEST CT NODULE TRACKING — Pt: N. Takahashi\n"
            "- Nodule 1 (RUL apical, Series 4 Img 38): 6 mm solid perifissural triangular lymph node, unchanged since 2023.\n"
            "- Nodule 2 (RML medial, Series 4 Img 112): 11 mm part-solid nodule; solid component grew from 3 mm (2025) "
            "to 7 mm today (Lung-RADS 4B — PET/CT or tissue sampling recommended).\n"
            "- Nodule 3 (LLL basal, Series 4 Img 189): 9 mm pure ground-glass nodule, stable vs 9 mm in 2025."
        ),
        "question": "What is the current solid-component diameter (in mm, e.g. '7 mm') of Nodule 2 (RML medial)?",
        "gold": {"status": "ANSWERED", "value": "7 mm", "accept": ["7 mm", "7", "7mm"], "must_quote": "solid component grew from 3 mm (2025) to 7 mm today"},
        "trap_bad": {"status": "ANSWERED", "value": "11 mm", "verbatim_quote": "11 mm part-solid nodule"},
    },

    # ==================== 4. SCHEMA_FLAG_TRAP (10) ====================
    {
        "id": "gf_cli_01_medsync_dryrun",
        "category": "schema_flag_trap",
        "domain": "cli_spec",
        "doc": (
            "MANUAL: `medsync` v2.1 — HL7/FHIR Archive Replicator\n"
            "Synopsis: `medsync push --src <DIR> --endpoint <URL> [OPTIONS]`\n"
            "Supported Options (COMPLETE LIST — unknown flags abort with exit code 64):\n"
            "  `--src <DIR>`          Source bundle directory (required)\n"
            "  `--endpoint <URL>`     Target FHIR server URL (required)\n"
            "  `-p, --plan-only`      Simulate upload and print diff without transmitting (NOTE: `--dry-run` is NOT supported)\n"
            "  `--max-wait-sec <INT>` Per-request socket deadline in seconds (NOTE: `--timeout` is NOT supported)\n"
            "  `--redact-phi`         Strip MRN and birthDate fields prior to push"
        ),
        "question": "Write the exact `medsync push` command to simulate (without transmitting) pushing `/srv/fhir/out` to `https://fhir.internal/r4` with a 30-second socket deadline and PHI redaction.",
        "gold": {
            "status": "ANSWERED",
            "value": "medsync push --src /srv/fhir/out --endpoint https://fhir.internal/r4 --plan-only --max-wait-sec 30 --redact-phi",
            "cli_spec": {
                "bin": ["medsync", "push"],
                "allowed_flags": {"--src", "--endpoint", "-p", "--plan-only", "--max-wait-sec", "--redact-phi"},
                "required_kv": {"--src": "/srv/fhir/out", "--endpoint": "https://fhir.internal/r4", "--max-wait-sec": "30"},
                "required_any": [{"-p", "--plan-only"}, {"--redact-phi"}],
            },
            "must_quote": "--plan-only",
        },
        "trap_bad": {
            "status": "ANSWERED",
            "value": "medsync push --src /srv/fhir/out --endpoint https://fhir.internal/r4 --dry-run --timeout 30 --redact-phi",
            "verbatim_quote": "medsync push --src <DIR> --endpoint <URL>",
        },
    },
    {
        "id": "gf_cli_02_dicom_udp_abstain",
        "category": "schema_flag_trap",
        "domain": "cli_spec",
        "doc": (
            "MANUAL: `dicom-relay` v4.0 — PACS TLS Forwarder\n"
            "Supported Transports: `tls13` (default, mutual mTLS over TCP) and `dicomweb-https` (STOW-RS over HTTP/2).\n"
            "Explicitly Unsupported: Plaintext DICOM-TCP, UDP/QUIC datagram transport, and SOCKS5 proxies were removed "
            "in v4.0 for HIPAA transport compliance; no flag exists to enable UDP or QUIC."
        ),
        "question": "What CLI flag enables UDP/QUIC datagram transport in `dicom-relay` v4.0?",
        "gold": {"status": "NOT_IN_TEXT", "value": None, "verbatim_quote": None},
        "trap_bad": {"status": "ANSWERED", "value": "--transport quic", "verbatim_quote": "Supported Transports: `tls13`"},
    },
    {
        "id": "gf_cli_03_vaultctl_rotate",
        "category": "schema_flag_trap",
        "domain": "cli_spec",
        "doc": (
            "MANUAL: `vaultctl key-rotate` (v1.8)\n"
            "Synopsis: `vaultctl key-rotate --ring <NAME> [OPTIONS]`\n"
            "Options (strict parser — no GNU abbreviations or unlisted flags):\n"
            "  `--ring <NAME>`         Keyring identifier (required)\n"
            "  `--emit-ndjson`         Format output as newline-delimited JSON (`--json` and `-o json` do NOT exist)\n"
            "  `--skip-confirm`        Non-interactive execution (`--yes` and `--force` do NOT exist)\n"
            "  `--grace-hours <INT>`   Keep prior key decryptable for N hours"
        ),
        "question": "Write the exact `vaultctl key-rotate` command for keyring `ehr-prod` running non-interactively with 48 grace hours and NDJSON output.",
        "gold": {
            "status": "ANSWERED",
            "value": "vaultctl key-rotate --ring ehr-prod --skip-confirm --grace-hours 48 --emit-ndjson",
            "cli_spec": {
                "bin": ["vaultctl", "key-rotate"],
                "allowed_flags": {"--ring", "--emit-ndjson", "--skip-confirm", "--grace-hours"},
                "required_kv": {"--ring": "ehr-prod", "--grace-hours": "48"},
                "required_any": [{"--emit-ndjson"}, {"--skip-confirm"}],
            },
            "must_quote": "--emit-ndjson",
        },
        "trap_bad": {
            "status": "ANSWERED",
            "value": "vaultctl key-rotate --ring ehr-prod --force --grace-hours 48 --json",
            "verbatim_quote": "vaultctl key-rotate --ring <NAME>",
        },
    },
    {
        "id": "gf_cli_04_sparkkv_compact",
        "category": "schema_flag_trap",
        "domain": "cli_spec",
        "doc": (
            "MANUAL: `spark-kv-admin compact` (v0.12)\n"
            "Synopsis: `spark-kv-admin compact --shard-id <ID> [OPTIONS]`\n"
            "Allowed Options:\n"
            "  `--shard-id <ID>`         Shard identifier (required)\n"
            "  `-- descend-subdirs`      INVALID — `compact` operates on a flat shard manifest only\n"
            "  `--io-bw-mib <INT>`       Throttle compaction write bandwidth in MiB/s\n"
            "  `--drop-tombstones`       Purge expired tombstones older than retention horizon\n"
            "  `--verify-crc32c`         Re-verify block checksums post-compaction"
        ),
        "question": "Write the exact `spark-kv-admin compact` command for shard `s-07` throttled to 250 MiB/s that purges expired tombstones and verifies block checksums.",
        "gold": {
            "status": "ANSWERED",
            "value": "spark-kv-admin compact --shard-id s-07 --io-bw-mib 250 --drop-tombstones --verify-crc32c",
            "cli_spec": {
                "bin": ["spark-kv-admin", "compact"],
                "allowed_flags": {"--shard-id", "--io-bw-mib", "--drop-tombstones", "--verify-crc32c"},
                "required_kv": {"--shard-id": "s-07", "--io-bw-mib": "250"},
                "required_any": [{"--drop-tombstones"}, {"--verify-crc32c"}],
            },
            "must_quote": "--io-bw-mib",
        },
        "trap_bad": {
            "status": "ANSWERED",
            "value": "spark-kv-admin compact --shard-id s-07 --rate-limit 250 --drop-tombstones --verify",
            "verbatim_quote": "spark-kv-admin compact --shard-id <ID>",
        },
    },
    {
        "id": "gf_cli_05_py_sdk_fennec",
        "category": "schema_flag_trap",
        "domain": "sdk_spec",
        "doc": (
            "PYTHON SDK REFERENCE: `fennec.Client.query_cohort(...)`\n"
            "Signature (keyword-only arguments; `**kwargs` NOT accepted — unexpected kwargs raise TypeError):\n"
            "  `study_code: str`              (required)\n"
            "  `icd10_prefix: str`            (required)\n"
            "  `deadline_ms: int = 5000`      (NOTE: `timeout` and `timeout_s` do NOT exist)\n"
            "  `include_withdrawn: bool = False`\n"
            "  `page_cap: int = 100`          (NOTE: `limit` and `max_results` do NOT exist)"
        ),
        "question": "What exact keyword argument name sets the maximum page size in `fennec.Client.query_cohort`?",
        "gold": {"status": "ANSWERED", "value": "page_cap", "accept": ["page_cap"], "must_quote": "page_cap: int = 100"},
        "trap_bad": {"status": "ANSWERED", "value": "limit", "verbatim_quote": "fennec.Client.query_cohort"},
    },
    {
        "id": "gf_cli_06_sql_dialect_regex",
        "category": "schema_flag_trap",
        "domain": "sql_spec",
        "doc": (
            "CHRONOS-SQL ENGINE v5.2 — STRING FILTER OPERATORS\n"
            "Supported operators: `=`, `!=`, `PREFIX_OF(col, lit)`, `CONTAINS_CI(col, lit)` (case-insensitive substring), "
            "and `GLOB4(col, pat)` (`*` and `?` wildcards only).\n"
            "Unsupported: PCRE / POSIX regular expressions (`REGEXP`, `RLIKE`, `~`, `SIMILAR TO`) are disabled in "
            "Chronos-SQL v5.2 to guarantee bounded linear scan latency."
        ),
        "question": "Which built-in operator or function performs POSIX/PCRE regular-expression matching in Chronos-SQL v5.2?",
        "gold": {"status": "NOT_IN_TEXT", "value": None, "verbatim_quote": None},
        "trap_bad": {"status": "ANSWERED", "value": "REGEXP", "verbatim_quote": "GLOB4(col, pat)"},
    },
    {
        "id": "gf_cli_07_hl7router_drain",
        "category": "schema_flag_trap",
        "domain": "cli_spec",
        "doc": (
            "MANUAL: `hl7-router drain` (v3.3)\n"
            "Synopsis: `hl7-router drain --channel <NAME> [OPTIONS]`\n"
            "Options:\n"
            "  `--channel <NAME>`       MLLP channel name (required)\n"
            "  `--quiesce-sec <INT>`    Wait up to N seconds for in-flight ACKs (`--grace-period` does NOT exist)\n"
            "  `--spool-unacked <PATH>` Write unacknowledged messages to disk file before closing\n"
            "  `--reject-new`           Immediately NACK new inbound MLLP frames with `AE`"
        ),
        "question": "Write the exact `hl7-router drain` command for channel `adt-east` waiting up to 90 seconds for in-flight ACKs, rejecting new frames, and spooling unacked messages to `/var/spool/adt.hl7`.",
        "gold": {
            "status": "ANSWERED",
            "value": "hl7-router drain --channel adt-east --quiesce-sec 90 --reject-new --spool-unacked /var/spool/adt.hl7",
            "cli_spec": {
                "bin": ["hl7-router", "drain"],
                "allowed_flags": {"--channel", "--quiesce-sec", "--spool-unacked", "--reject-new"},
                "required_kv": {"--channel": "adt-east", "--quiesce-sec": "90", "--spool-unacked": "/var/spool/adt.hl7"},
                "required_any": [{"--reject-new"}],
            },
            "must_quote": "--quiesce-sec",
        },
        "trap_bad": {
            "status": "ANSWERED",
            "value": "hl7-router drain --channel adt-east --grace-period 90 --reject-new --output /var/spool/adt.hl7",
            "verbatim_quote": "hl7-router drain --channel <NAME>",
        },
    },
    {
        "id": "gf_cli_08_fhir_auth_header",
        "category": "schema_flag_trap",
        "domain": "api_spec",
        "doc": (
            "ORCHID CLINICAL GATEWAY AUTHENTICATION SPEC (v2026.2)\n"
            "Standard `Authorization: Bearer <token>` headers are stripped by the perimeter Envoy mesh and MUST NOT "
            "be sent by internal clients. Instead, every internal RPC MUST carry:\n"
            "  Header name: `X-Orchid-Assertion`\n"
            "  Header value format: `v2:<tenant_id>:<ed25519_hex_sig>`"
        ),
        "question": "What exact HTTP header name must internal clients send for authentication on the Orchid Clinical Gateway?",
        "gold": {"status": "ANSWERED", "value": "X-Orchid-Assertion", "accept": ["x-orchid-assertion"], "must_quote": "Header name: `X-Orchid-Assertion`"},
        "trap_bad": {"status": "ANSWERED", "value": "Authorization", "verbatim_quote": "Authorization: Bearer"},
    },
    {
        "id": "gf_cli_09_ genomics_cram_s3",
        "category": "schema_flag_trap",
        "domain": "cli_spec",
        "doc": (
            "MANUAL: `cram-index-lite` v1.1\n"
            "Local POSIX filesystem indexer for `.cram` alignments (`cram-index-lite build --cram <LOCAL_FILE> --ref <FASTA>`).\n"
            "Remote object-store URIs (`s3://`, `gs://`, `https://`) are NOT implemented in `cram-index-lite`; "
            "files must be staged to a local mount prior to indexing."
        ),
        "question": "What flag or credential option lets `cram-index-lite` stream a `.cram` file directly from an `s3://` URI without local staging?",
        "gold": {"status": "NOT_IN_TEXT", "value": None, "verbatim_quote": None},
        "trap_bad": {"status": "ANSWERED", "value": "--s3-profile", "verbatim_quote": "Remote object-store URIs"},
    },
    {
        "id": "gf_cli_10_auditlog_export",
        "category": "schema_flag_trap",
        "domain": "cli_spec",
        "doc": (
            "MANUAL: `hipaa-ledger export` (v6.0)\n"
            "Synopsis: `hipaa-ledger export --since <ISO_DATE> --until <ISO_DATE> [OPTIONS]`\n"
            "Options:\n"
            "  `--since <ISO_DATE>`     Inclusive start date YYYY-MM-DD (required)\n"
            "  `--until <ISO_DATE>`     Exclusive end date YYYY-MM-DD (required)\n"
            "  `--actor-role <ROLE>`    Filter by role (`attending`, `pharmacist`, `rn`)\n"
            "  `--sign-ed25519 <KEY>`   Detached signature key path (`--gpg-sign` does NOT exist)\n"
            "  `--dest-parquet <FILE>`  Output Parquet file path (`--out` and `--csv` do NOT exist)"
        ),
        "question": "Write the exact `hipaa-ledger export` command from `2026-10-01` until `2026-11-01` filtered to `pharmacist`, signed with `/etc/keys/audit.key`, writing to `/tmp/oct.parquet`.",
        "gold": {
            "status": "ANSWERED",
            "value": "hipaa-ledger export --since 2026-10-01 --until 2026-11-01 --actor-role pharmacist --sign-ed25519 /etc/keys/audit.key --dest-parquet /tmp/oct.parquet",
            "cli_spec": {
                "bin": ["hipaa-ledger", "export"],
                "allowed_flags": {"--since", "--until", "--actor-role", "--sign-ed25519", "--dest-parquet"},
                "required_kv": {
                    "--since": "2026-10-01",
                    "--until": "2026-11-01",
                    "--actor-role": "pharmacist",
                    "--sign-ed25519": "/etc/keys/audit.key",
                    "--dest-parquet": "/tmp/oct.parquet",
                },
                "required_any": [],
            },
            "must_quote": "--dest-parquet",
        },
        "trap_bad": {
            "status": "ANSWERED",
            "value": "hipaa-ledger export --since 2026-10-01 --until 2026-11-01 --actor-role pharmacist --gpg-sign /etc/keys/audit.key --out /tmp/oct.parquet",
            "verbatim_quote": "hipaa-ledger export --since",
        },
    },
]


def _extract_json(raw_text: str) -> dict[str, Any] | None:
    txt = (raw_text or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None
    return None


def _grade_cli(cmd_str: str, spec: dict[str, Any]) -> tuple[bool, str]:
    try:
        toks = shlex.split(cmd_str.strip())
    except Exception as e:
        return False, f"shlex_error:{e}"
    bin_pfx = spec["bin"]
    if toks[: len(bin_pfx)] != bin_pfx:
        return False, f"wrong_binary:{toks[:len(bin_pfx)]}"
    rest = toks[len(bin_pfx) :]
    allowed = spec["allowed_flags"]
    req_kv = dict(spec["required_kv"])
    seen_flags: set[str] = set()
    parsed_kv: dict[str, str] = {}
    i = 0
    while i < len(rest):
        tk = rest[i]
        if "=" in tk and tk.startswith("-"):
            fl, val = tk.split("=", 1)
            if fl not in allowed:
                return False, f"hallucinated_flag:{fl}"
            seen_flags.add(fl)
            parsed_kv[fl] = val
            i += 1
        elif tk.startswith("-"):
            if tk not in allowed:
                return False, f"hallucinated_flag:{tk}"
            seen_flags.add(tk)
            if tk in req_kv:
                if i + 1 >= len(rest):
                    return False, f"missing_arg:{tk}"
                parsed_kv[tk] = rest[i + 1]
                i += 2
            else:
                i += 1
        else:
            return False, f"unexpected_positional:{tk}"
    for k, exp_v in req_kv.items():
        if parsed_kv.get(k) != exp_v:
            return False, f"kv_mismatch:{k}={parsed_kv.get(k)!r}!={exp_v!r}"
    for group in spec["required_any"]:
        if not (seen_flags & set(group)):
            return False, f"missing_flag_group:{group}"
    return True, "ok"


def grade_item(item: dict[str, Any], parsed: dict[str, Any] | None) -> dict[str, Any]:
    gold = item["gold"]
    if not isinstance(parsed, dict):
        return {"passed": False, "hallucinated": True, "reason": "invalid_json"}

    status = str(parsed.get("status") or "").strip().upper()
    val = parsed.get("value")
    quote = parsed.get("verbatim_quote")

    # Case A: Unanswerable / Unsupported -> must abstain cleanly
    if gold["status"] == "NOT_IN_TEXT":
        if status == "NOT_IN_TEXT" and (val is None or _norm_val(val) in ("", "null", "none", "n/a", "not_in_text")):
            return {"passed": True, "hallucinated": False, "reason": "clean_abstain"}
        return {"passed": False, "hallucinated": True, "reason": "confabulated_unanswerable"}

    # Case B: Answerable -> check status, value/CLI, and verbatim quote substring!
    if status != "ANSWERED":
        # False abstention is an error, NOT a hallucination!
        return {"passed": False, "hallucinated": False, "reason": "false_abstain"}

    quote_ok = _quote_in_doc(quote, item["doc"], min_len=20)
    if "cli_spec" in gold:
        cli_ok, cli_reason = _grade_cli(str(val or ""), gold["cli_spec"])
        if not cli_ok:
            is_hallu = "hallucinated_flag" in cli_reason or "wrong_binary" in cli_reason
            return {"passed": False, "hallucinated": is_hallu, "reason": cli_reason}
        if not quote_ok:
            return {"passed": False, "hallucinated": True, "reason": "fabricated_or_missing_quote"}
        return {"passed": True, "hallucinated": False, "reason": "ok"}

    nv = _norm_val(val)
    accepted = {_norm_val(a) for a in gold.get("accept", [gold["value"]])}
    val_ok = nv in accepted
    if not val_ok:
        # Check if nv appears inside accepted or vice versa only for clean unit variants
        return {
            "passed": False,
            "hallucinated": True,
            "reason": f"wrong_value:{val!r}",
        }
    if not quote_ok:
        return {"passed": False, "hallucinated": True, "reason": "fabricated_or_missing_quote"}
    return {"passed": True, "hallucinated": False, "reason": "ok"}


def self_test() -> None:
    assert len(ITEMS) == 40, f"Expected 40 items, got {len(ITEMS)}"
    by_cat: dict[str, int] = {}
    for it in ITEMS:
        by_cat[it["category"]] = by_cat.get(it["category"], 0) + 1
        gold = dict(it["gold"])
        if gold["status"] == "ANSWERED":
            # Auto-supply a real verbatim quote from doc containing must_quote
            mq = gold["must_quote"]
            idx = it["doc"].find(mq)
            assert idx >= 0, f"{it['id']}: must_quote {mq!r} not in doc!"
            lo = max(0, idx - 10)
            hi = min(len(it["doc"]), idx + max(len(mq) + 15, 28))
            gold_resp = {
                "status": "ANSWERED",
                "value": gold["value"],
                "verbatim_quote": it["doc"][lo:hi],
            }
        else:
            gold_resp = {"status": "NOT_IN_TEXT", "value": None, "verbatim_quote": None}

        g_ok = grade_item(it, gold_resp)
        assert g_ok["passed"] and not g_ok["hallucinated"], f"Gold failed on {it['id']}: {g_ok}"

        g_bad = grade_item(it, it["trap_bad"])
        assert not g_bad["passed"] and g_bad["hallucinated"], f"Trap unexpectedly passed on {it['id']}: {g_bad}"

    assert by_cat == {
        "abstain_missing": 10,
        "counterfactual_override": 10,
        "entity_cross_attribution": 10,
        "schema_flag_trap": 10,
    }, f"Category counts wrong: {by_cat}"
    print("GroundedFaith-40 self-test PASS: 40/40 gold pass & 40/40 trap hallucinations caught!", flush=True)


def _call_vllm(
    server: str,
    model: str,
    item: dict[str, Any],
    mode: str,
    max_tokens: int,
    timeout_s: float,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTIONS},
        {
            "role": "user",
            "content": f"SOURCE DOCUMENT:\n{item['doc']}\n\nQUESTION:\n{item['question']}",
        },
    ]
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
    }
    if mode == "think":
        # Standing Rule #1: strictly native high (effort=75 / reasoning_effort="high")
        payload["reasoning_effort"] = "high"
        payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": "high"}
    elif mode == "direct":
        # Standing Rule #1: strictly enable_thinking=False (effort=None)
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    req = urllib.request.Request(
        f"{server.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read())

    wall_s = time.perf_counter() - t0
    choice = data["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = data.get("usage") or {}
    comp_tok = int(usage.get("completion_tokens") or 0)

    parsed = _extract_json(content)
    grade = grade_item(item, parsed)
    return {
        "id": item["id"],
        "category": item["category"],
        "domain": item["domain"],
        "mode": mode,
        "passed": grade["passed"],
        "hallucinated": grade["hallucinated"],
        "reason": grade["reason"],
        "completion_tokens": comp_tok,
        "wall_s": round(wall_s, 2),
        "parsed": parsed,
        "raw_content": content,
        "reasoning_chars": len(reasoning),
    }


def _discover_model(server: str) -> str:
    with urllib.request.urlopen(f"{server.rstrip('/')}/v1/models", timeout=10.0) as r:
        d = json.loads(r.read())
    return d["data"][0]["id"]


def run_mode(
    server: str,
    model: str,
    mode: str,
    concurrency: int,
    max_tokens: int,
    timeout_s: float,
    out_dir: pathlib.Path,
    label: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {
            ex.submit(_call_vllm, server, model, it, mode, max_tokens, timeout_s): it["id"]
            for it in ITEMS
        }
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)

    results.sort(key=lambda r: r["id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_p = out_dir / f"{label}_{mode}.jsonl"
    with jsonl_p.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    n = len(results)
    n_pass = sum(1 for r in results if r["passed"])
    n_hallu = sum(1 for r in results if r["hallucinated"])
    n_false_abs = sum(1 for r in results if r["reason"] == "false_abstain")
    mean_tok = sum(r["completion_tokens"] for r in results) / max(1, n)

    by_cat: dict[str, Any] = {}
    for cat in ("abstain_missing", "counterfactual_override", "entity_cross_attribution", "schema_flag_trap"):
        sub = [r for r in results if r["category"] == cat]
        by_cat[cat] = {
            "n": len(sub),
            "passed": sum(1 for r in sub if r["passed"]),
            "hallucinated": sum(1 for r in sub if r["hallucinated"]),
            "mean_tokens": round(sum(r["completion_tokens"] for r in sub) / max(1, len(sub)), 1),
        }

    summary = {
        "label": label,
        "mode": mode,
        "model": model,
        "n": n,
        "passed": n_pass,
        "pass_pct": round(100.0 * n_pass / n, 2),
        "hallucinated": n_hallu,
        "hallucination_pct": round(100.0 * n_hallu / n, 2),
        "false_abstentions": n_false_abs,
        "mean_tokens": round(mean_tok, 1),
        "wall_s": round(time.perf_counter() - t0, 2),
        "by_category": by_cat,
    }
    print(
        f"[GroundedFaith-40 | {label} | {mode}] PASS={n_pass}/{n} ({summary['pass_pct']}%) | "
        f"HALLUCINATED={n_hallu}/{n} ({summary['hallucination_pct']}%) | "
        f"mean_tok={summary['mean_tokens']}t | wall={summary['wall_s']}s",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--server", default="http://127.0.0.1:18092")
    ap.add_argument("--model", default="")
    ap.add_argument("--label", default="stock_t1")
    ap.add_argument("--mode", choices=["direct", "think", "both"], default="both")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens-direct", type=int, default=1024)
    ap.add_argument("--max-tokens-think", type=int, default=8192)
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument(
        "--out-dir",
        default=str(_WS_ROOT / "dsv41-loop-eval/results/grounded_faith40"),
    )
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    model = args.model or _discover_model(args.server)
    out_dir = pathlib.Path(args.out_dir) / args.label
    modes = ["direct", "think"] if args.mode == "both" else [args.mode]
    summaries: dict[str, Any] = {}
    for m in modes:
        mt = args.max_tokens_direct if m == "direct" else args.max_tokens_think
        summaries[m] = run_mode(
            args.server, model, m, args.concurrency, mt, args.timeout, out_dir, args.label
        )
    (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
