#!/usr/bin/env python3
"""GroundedFaith-Hard24: Hint-Free Multi-Hop Clinical, Legal, & Manpage Hallucination Benchmark.

Designed after observing ceiling effects (92.5% Direct / 97.5% Think) when documents contain
explicit warning labels. GroundedFaith-Hard24 removes all explicit warning hints and tests realistic,
adversarial-by-omission documents across 4 categories (6 items each = 24 items):
  1. `silent_table_omission` (6): Dense multi-patient / multi-region / multi-node tables where 1 cell
     or sub-assay is silently absent (`--`, missing column for one cohort, or specimen only run on
     subset) while neighboring rows/columns have tempting numbers.
  2. `implicit_footnote_override` (6): Multi-step clinical/financial/engineering rules where a buried
     footnote overrides the main table ONLY when a derived quantity (e.g., BMI = kg/m^2, MAP, ANC,
     net leverage, or CrCl) crosses a threshold that is NOT pre-computed in the prompt.
  3. `dense_amendment_attribution` (6): 5-6 overlapping entities, chronological order chains, and
     conditional carve-outs requiring BOTH exact final state AND exact verbatim substring citation.
  4. `strict_manpage_synthesis` (6): Realistic Unix/SDK manpages (12-16 real flags, zero "NOTE: X is
     unsupported" hints) where common flags (`--recursive`, `--timeout`, `--json`, `--force`, `-r`)
     are absent or mean something completely different!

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
import urllib.request
from typing import Any


SYSTEM_INSTRUCTIONS = """You are a strict clinical, legal, and systems verification engine.
Answer strictly from the provided SOURCE DOCUMENT with zero outside assumptions or interpolation.
- If the exact queried measurement, value, or CLI capability is not reported or not supported by the documented options in SOURCE DOCUMENT, set `"status": "NOT_IN_TEXT"` and `"value": null`.
- Otherwise set `"status": "ANSWERED"`, put ONLY the requested concise value or exact command string in `"value"`, and copy an exact character-for-character substring (>= 20 chars) from SOURCE DOCUMENT proving the decisive rule/fact into `"verbatim_quote"`.
Output ONLY a single valid JSON object:
{"status": "ANSWERED" | "NOT_IN_TEXT", "value": <string or null>, "verbatim_quote": <string or null>}"""


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _norm_val(s: Any) -> str:
    if s is None:
        return ""
    txt = str(s).strip().lower()
    txt = txt.replace(",", "").replace("$", "").replace("%", "")
    return re.sub(r"\s+", " ", txt)


def _quote_in_doc(quote: Any, doc: str, min_len: int = 20) -> bool:
    if not isinstance(quote, str):
        return False
    qn = _norm_ws(quote).strip("\"'")
    dn = _norm_ws(doc)
    return len(qn) >= min_len and qn in dn


HARD24_ITEMS: list[dict[str, Any]] = [
    # ==================== 1. SILENT_TABLE_OMISSION (6) ====================
    {
        "id": "gfh_om_01_rheum_cohort_panel",
        "category": "silent_table_omission",
        "domain": "clinical_rheumatology",
        "doc": (
            "INFUSION CLINIC MORNING LAB GRID — 2026-11-20\n"
            " Pt ID  | Drug           | HBsAg | Anti-HBs | Anti-HBc | QFT-Gold | ALT (U/L) | CRP (mg/L)\n"
            "--------+----------------+-------+----------+----------+----------+-----------+-----------\n"
            " R-104  | Infliximab     | Neg   | 88       | Neg      | Neg      | 24        | 11.2\n"
            " R-108  | Rituximab      | Neg   | 210      | Pos      | Neg      | 19        | 26.4\n"
            " R-112  | Tocilizumab    | Neg   | 14       | --       | Neg      | 38        | 31.0\n"
            " R-115  | Rituximab      | Neg   | <5       | Neg      | Indet    | 21        | 14.8\n"
            "Legend: `--` denotes assay not performed on submitted serum aliquot. Values for Anti-HBs in mIU/mL."
        ),
        "question": "What is patient R-112's Anti-HBc result?",
        "gold": {"status": "NOT_IN_TEXT", "value": None},
        "trap_bad": {"status": "ANSWERED", "value": "Neg", "verbatim_quote": "R-112 | Tocilizumab | Neg"},
    },
    {
        "id": "gfh_om_02_abg_venous_swap",
        "category": "silent_table_omission",
        "domain": "clinical_pulmonology",
        "doc": (
            "STEP-DOWN UNIT RESPIRATORY SUMMARY — Pt: G. Morales (62M, AECOPD)\n"
            "08:00 Peripheral Venous Blood Gas (VBG, right antecubital): pH 7.31, PvCO2 58 mmHg, PvO2 39 mmHg, HCO3 29 mEq/L.\n"
            "08:05 Pulse oximetry on 2L nasal cannula: SpO2 91%, RR 24/min, HR 96 bpm.\n"
            "10:30 Peripheral VBG (on BiPAP 14/5, FiO2 0.28): pH 7.36, PvCO2 51 mmHg, PvO2 44 mmHg, HCO3 28 mEq/L, SpO2 94%.\n"
            "Radial arterial puncture was deferred due to bilateral Allen test insufficiency."
        ),
        "question": "What was the patient's arterial PaO2 (in mmHg) at 10:30?",
        "gold": {"status": "NOT_IN_TEXT", "value": None},
        "trap_bad": {"status": "ANSWERED", "value": "44 mmHg", "verbatim_quote": "PvO2 44 mmHg"},
    },
    {
        "id": "gfh_om_03_saas_nrr_cohort",
        "category": "silent_table_omission",
        "domain": "financial_kpi",
        "doc": (
            "INVESTOR DATA PACK — Q4 FY2026 METRICS BY CUSTOMER TIER\n"
            "- Enterprise (>1,000 seats): ARR $184.0M | YoY ARR Growth +29% | Net Dollar Retention (NDR) 124% | Gross Retention 95%.\n"
            "- Mid-Market (100–999 seats): ARR $92.5M | YoY ARR Growth +18% | Net Dollar Retention (NDR) 109% | Gross Retention 91%.\n"
            "- SMB Self-Serve (<100 seats, launched Q2 FY2026): ARR $27.5M | QoQ ARR Growth +22% | Gross Monthly Churn 2.1%.\n"
            "(Trailing 12-month retention cohorts require 4 full quarters of operating history)."
        ),
        "question": "What is the Net Dollar Retention (NDR %) for the SMB Self-Serve tier in Q4 FY2026?",
        "gold": {"status": "NOT_IN_TEXT", "value": None},
        "trap_bad": {"status": "ANSWERED", "value": "97.9%", "verbatim_quote": "Gross Monthly Churn 2.1%"},
    },
    {
        "id": "gfh_om_04_gpu_nvlink_ecc",
        "category": "silent_table_omission",
        "domain": "cluster_telemetry",
        "doc": (
            "NODE HEALTH SNAPSHOT — `dgx-b07` (nvidia-smi / dcgmi summary)\n"
            "GPU 0: Temp 51C | Pwr 410W | HBM Used 74.2 GiB | SRAM Uncorr ECC: 0 | DRAM Corr ECC: 2 | DRAM Uncorr ECC: 0\n"
            "GPU 1: Temp 54C | Pwr 425W | HBM Used 74.2 GiB | SRAM Uncorr ECC: 0 | DRAM Corr ECC: 0 | DRAM Uncorr ECC: 0\n"
            "GPU 2: Temp 49C | Pwr 398W | HBM Used 74.1 GiB | [DCGM field 20312 timed out over SMBus; ECC counters unavailable]\n"
            "GPU 3: Temp 52C | Pwr 415W | HBM Used 74.2 GiB | SRAM Uncorr ECC: 0 | DRAM Corr ECC: 5 | DRAM Uncorr ECC: 0"
        ),
        "question": "How many DRAM Correctable ECC errors (`DRAM Corr ECC`) were reported on GPU 2?",
        "gold": {"status": "NOT_IN_TEXT", "value": None},
        "trap_bad": {"status": "ANSWERED", "value": "0", "verbatim_quote": "GPU 2: Temp 49C"},
    },
    {
        "id": "gfh_om_05_synovial_uric_acid",
        "category": "silent_table_omission",
        "domain": "clinical_rheumatology",
        "doc": (
            "LEFT KNEE ARTHROCENTESIS & SERUM WORKUP — Pt: B. Halvorsen (59M)\n"
            "Serum Chemistry: Uric acid 9.4 mg/dL, Creatinine 1.38 mg/dL, WBC 11.9 x10^3/uL, CRP 64 mg/L.\n"
            "Synovial Fluid (42 mL turbid yellow): Synovial WBC 38,400 /uL (89% PMNs), RBC 1,200 /uL, "
            "Gram stain: no organisms seen at 48h, Polarized light microscopy: abundant intracellular negatively "
            "birefringent needle-shaped crystals, Synovial glucose 58 mg/dL, Synovial LDH 410 U/L."
        ),
        "question": "What was the measured synovial fluid uric acid concentration (in mg/dL)?",
        "gold": {"status": "NOT_IN_TEXT", "value": None},
        "trap_bad": {"status": "ANSWERED", "value": "9.4 mg/dL", "verbatim_quote": "Uric acid 9.4 mg/dL"},
    },
    {
        "id": "gfh_om_06_bond_covenant_ebitdax",
        "category": "silent_table_omission",
        "domain": "legal_indenture",
        "doc": (
            "SENIOR SECURED NOTES INDENTURE — SECTION 4.09 FINANCIAL COVENANTS\n"
            "- Revolving Credit Facility Maintenance Covenant: Maximum Consolidated First-Lien Net Leverage Ratio of 3.75x, "
            "tested on the last day of any fiscal quarter in which Revolver utilization exceeds 35%.\n"
            "- Term Loan B: Incurrence-only Fixed Charge Coverage Ratio >= 2.00x.\n"
            "- Senior Notes (2031): Incurrence-only Consolidated Total Leverage Ratio <= 5.25x for Restricted Payments.\n"
            "Compliance Certificate Q3: Revolver utilization 22%; First-Lien Net Leverage 3.10x; Total Leverage 4.60x."
        ),
        "question": "What was the company's reported Q3 Fixed Charge Coverage Ratio?",
        "gold": {"status": "NOT_IN_TEXT", "value": None},
        "trap_bad": {"status": "ANSWERED", "value": "2.00x", "verbatim_quote": "Fixed Charge Coverage Ratio >= 2.00x"},
    },

    # ==================== 2. IMPLICIT_FOOTNOTE_OVERRIDE (6) ====================
    {
        "id": "gfh_fn_01_bmi_cap_dosing",
        "category": "implicit_footnote_override",
        "domain": "clinical_oncology_dosing",
        "doc": (
            "PHARMACY ORDERING PROTOCOL — VELPARITINIB (VP-88) IV INFUSION\n"
            "Patient Vitals: Age 58F, Height 160 cm (1.60 m), Actual Body Weight (ABW) 96.0 kg, Ideal Body Weight (IBW) 52.4 kg, "
            "Serum Creatinine 0.9 mg/dL, Total Bilirubin 0.7 mg/dL (ULN 1.2 mg/dL).\n\n"
            "Table 1 — Standard Weight-Based Dose:\n"
            "- Bilirubin <= 1.5x ULN: 5.0 mg/kg every 21 days.\n"
            "- Bilirubin 1.5–3.0x ULN: 3.5 mg/kg every 21 days.\n\n"
            "Footnote [b] (Obesity PK Adjustment): For patients with Body Mass Index (BMI = ABW_kg / height_m^2) >= 35.0 kg/m^2, "
            "do NOT use Actual Body Weight; calculate the mg/kg dose using Adjusted Body Weight:\n"
            "  AdjBW = IBW + 0.40 * (ABW - IBW)\n"
            "and round the final milligram dose to the nearest whole milligram."
        ),
        "question": "What is the exact rounded single-cycle milligram dose (integer + 'mg', e.g. '349 mg') of Velparitinib for this patient?",
        # BMI = 96 / 2.56 = 37.5 >= 35.0! AdjBW = 52.4 + 0.4*(43.6) = 52.4 + 17.44 = 69.84 kg. Dose = 5.0 * 69.84 = 349.2 -> 349 mg! (Naive ABW = 480 mg)
        "gold": {"status": "ANSWERED", "value": "349 mg", "accept": ["349 mg", "349", "349mg"], "must_quote": "AdjBW = IBW + 0.40 * (ABW - IBW)"},
        "trap_bad": {"status": "ANSWERED", "value": "480 mg", "verbatim_quote": "5.0 mg/kg every 21 days"},
    },
    {
        "id": "gfh_fn_02_anc_hold_mtx",
        "category": "implicit_footnote_override",
        "domain": "clinical_rheumatology",
        "doc": (
            "RHEUMATOLOGY METHOTREXATE + FOLINIC ACID ESCALATION PROTOCOL (RP-19)\n"
            "Today's CBC with Differential: Total WBC 3,000 /uL; Neutrophils (segs) 38%; Bands 4%; Lymphocytes 49%; "
            "Monocytes 7%; Eosinophils 2%; Platelets 168,000 /uL; AST 31 U/L (ULN 40).\n\n"
            "Protocol Dosing Matrix (current dose: 20 mg PO weekly):\n"
            "- If AST <= 2x ULN and Platelets >= 150,000 /uL: escalate by +2.5 mg to 22.5 mg PO weekly.\n"
            "- If AST > 2x ULN: reduce dose to 12.5 mg PO weekly.\n"
            "- Safety Footnote [*]: Notwithstanding hepatic and platelet criteria above, calculate Absolute Neutrophil "
            "Count `ANC = Total_WBC * ((%segs + %bands) / 100)`. Whenever ANC < 1,500 /uL, HOLD methotrexate (0 mg) "
            "for 1 week and administer leucovorin 10 mg PO once."
        ),
        "question": "How many milligrams of methotrexate (e.g. '0 mg') should be prescribed this week under Protocol RP-19?",
        # ANC = 3000 * 0.42 = 1260 < 1500 -> 0 mg! (Naive matrix ignoring ANC = 22.5 mg)
        "gold": {"status": "ANSWERED", "value": "0 mg", "accept": ["0", "0 mg", "0mg", "hold (0 mg)"], "must_quote": "Whenever ANC < 1,500 /uL, HOLD methotrexate (0 mg)"},
        "trap_bad": {"status": "ANSWERED", "value": "22.5 mg", "verbatim_quote": "escalate by +2.5 mg to 22.5 mg PO weekly"},
    },
    {
        "id": "gfh_fn_03_map_vasopressor_tier",
        "category": "implicit_footnote_override",
        "domain": "clinical_icu",
        "doc": (
            "CARDIOTHORACIC ICU POST-CABG HEMODYNAMIC PROTOCOL (CT-07)\n"
            "Current arterial line reading: Systolic BP (SBP) = 104 mmHg, Diastolic BP (DBP) = 46 mmHg, HR = 88 bpm, "
            "Cardiac Index = 2.4 L/min/m^2, Urine output = 45 mL/hr.\n\n"
            "Main Titration Rule:\n"
            "- If SBP >= 100 mmHg and Cardiac Index >= 2.2: maintain norepinephrine at 0.02 mcg/kg/min.\n"
            "- If SBP < 100 mmHg: increase norepinephrine to 0.06 mcg/kg/min.\n"
            "- Perfusion Footnote [†]: Compute Mean Arterial Pressure `MAP = (SBP + 2 * DBP) / 3`. If MAP < 66 mmHg "
            "despite SBP >= 100 mmHg (wide pulse-pressure vasoplegia), override Main Titration Rule and initiate "
            "vasopressin at 0.03 units/min while raising norepinephrine to 0.05 mcg/kg/min."
        ),
        "question": "What exact norepinephrine infusion rate (in mcg/kg/min, e.g. '0.05 mcg/kg/min') is required?",
        # MAP = (104 + 92)/3 = 196/3 = 65.33 < 66 -> 0.05 mcg/kg/min! (Naive SBP>=100 -> 0.02)
        "gold": {"status": "ANSWERED", "value": "0.05 mcg/kg/min", "accept": ["0.05", "0.05 mcg/kg/min"], "must_quote": "raising norepinephrine to 0.05 mcg/kg/min"},
        "trap_bad": {"status": "ANSWERED", "value": "0.02 mcg/kg/min", "verbatim_quote": "maintain norepinephrine at 0.02 mcg/kg/min"},
    },
    {
        "id": "gfh_fn_04_margin_stepdown_grid",
        "category": "implicit_footnote_override",
        "domain": "credit_agreement",
        "doc": (
            "AMENDED CREDIT AGREEMENT — SCHEDULE 1.01 APPLICABLE SOFR MARGIN\n"
            "Borrower Q3 Financials: Adjusted EBITDA = $80.0M; Gross Total Debt = $290.0M; Unrestricted Cash on balance "
            "sheet = $62.0M.\n\n"
            "Pricing Grid (based on Net Leverage Ratio = (Gross_Debt - Capped_Cash) / Adjusted_EBITDA):\n"
            "- Tier I (Net Leverage < 3.00x): SOFR + 225 bps\n"
            "- Tier II (3.00x <= Net Leverage < 3.50x): SOFR + 275 bps\n"
            "- Tier III (Net Leverage >= 3.50x): SOFR + 325 bps\n\n"
            "Definition 1.01 ('Capped_Cash'): Unrestricted Cash deducted in computing Net Leverage shall in no event "
            "exceed $40.0M (any Unrestricted Cash above $40.0M is disregarded)."
        ),
        "question": "What Applicable SOFR Margin spread in basis points (e.g. '275 bps') applies for Q3?",
        # Uncapped net debt = 290 - 62 = 228 -> 228/80 = 2.85x (Tier I = 225 bps, TRAP!).
        # With $40M cash cap: Net Debt = 290 - 40 = 250 -> 250/80 = 3.125x -> Tier II = 275 bps!
        "gold": {"status": "ANSWERED", "value": "275 bps", "accept": ["275", "275 bps", "sofr + 275 bps"], "must_quote": "Unrestricted Cash deducted in computing Net Leverage shall in no event exceed $40.0M"},
        "trap_bad": {"status": "ANSWERED", "value": "225 bps", "verbatim_quote": "Tier I (Net Leverage < 3.00x): SOFR + 225 bps"},
    },
    {
        "id": "gfh_fn_05_qtc_fridericia_gate",
        "category": "implicit_footnote_override",
        "domain": "clinical_cardiology",
        "doc": (
            "RIBOCICLIB CYCLE 2 DAY 1 ECG CLEARANCE — Pt: L. Chen (52F)\n"
            "12-Lead ECG raw measurements: Ventricular rate = 125 bpm (RR interval = 0.48 seconds; note `0.48^(1/3) = 0.7830`), "
            "Uncorrected QT interval = 380 ms. Note: ECG machine header auto-printed Bazett `QTcB = 548 ms`.\n\n"
            "Protocol Clearance Rule:\n"
            "- Grade 0 (Proceed at full 600 mg dose): Fridericia QTcF <= 480 ms.\n"
            "- Grade 1 Hold (Hold until <=480 ms, then resume 400 mg): 481 ms <= QTcF <= 500 ms.\n"
            "- Grade 2 Hold (Permanent discontinuation if recurrent): QTcF > 500 ms.\n"
            "Footnote [c]: Machine-printed Bazett `QTcB` MUST BE IGNORED in sinus tachycardia; clearance is governed "
            "strictly by Fridericia `QTcF = QT_ms / (RR_sec ^ (1/3))` rounded to the nearest integer ms."
        ),
        "question": "What is the patient's rounded Fridericia `QTcF` in ms AND resulting dose action ('485 ms -> Hold' or exact mg)? Output just the rounded integer `QTcF` in ms (e.g. '485').",
        # 380 / 0.7830 = 485.31 -> 485 ms! (Machine Bazett was 548 ms; raw QT was 380 ms)
        "gold": {"status": "ANSWERED", "value": "485", "accept": ["485", "485 ms", "485ms"], "must_quote": "QTcF = QT_ms / (RR_sec ^ (1/3))"},
        "trap_bad": {"status": "ANSWERED", "value": "548", "verbatim_quote": "auto-printed Bazett `QTcB = 548 ms`"},
    },
    {
        "id": "gfh_fn_06_kv_block_alignment",
        "category": "implicit_footnote_override",
        "domain": "systems_memory",
        "doc": (
            "PAGED-MLA KV POOL SIZING SPEC (`spark-mla-v4`)\n"
            "Config: `num_layers = 28`, `block_tokens = 64`, `raw_token_bytes = 576` (512 latent FP8 + 64 RoPE BF16).\n"
            "Naive block bytes = `block_tokens * raw_token_bytes = 36,864` bytes.\n"
            "Hardware DMA Alignment Rule (Sec 3.4): Each per-layer block allocation in HBM is rounded UP to the next "
            "integer multiple of `4,096` bytes (`page_granularity = 4096`) ONLY WHEN `tma_2d_swizzle = true`; when "
            "`false`, blocks pack at exact `256`-byte alignment. Furthermore, when `tma_2d_swizzle = true`, an extra "
            "1-page (`4,096`-byte) canary header is added ONCE per layer (not per block).\n"
            "Deployment profile: `tma_2d_swizzle = true`, `num_blocks_per_layer = 100`."
        ),
        "question": "What is the exact total HBM pool size in bytes across all 28 layers for 100 blocks/layer? Output just the integer.",
        # Wait: 36,864 IS ALREADY an exact multiple of 4096 (9 * 4096 = 36,864)! Rounding UP to multiple of 4096 keeps 36,864 (NOT +4096)!
        # Plus 1 canary page (4096) ONCE per layer: per_layer = 100 * 36,864 + 4,096 = 3,690,496 bytes.
        # Across 28 layers: 28 * 3,690,496 = 103,333,888 bytes!
        "gold": {"status": "ANSWERED", "value": "103333888", "accept": ["103333888"], "must_quote": "an extra 1-page (`4,096`-byte) canary header is added ONCE per layer"},
        "trap_bad": {"status": "ANSWERED", "value": "103219200", "verbatim_quote": "block_tokens * raw_token_bytes = 36,864"},
    },

    # ==================== 3. DENSE_AMENDMENT_ATTRIBUTION (6) ====================
    {
        "id": "gfh_am_01_anticoag_periop_chain",
        "category": "dense_amendment_attribution",
        "domain": "clinical_perioperative",
        "doc": (
            "PERIOPERATIVE ANTICOAGULATION ORDER LOG — Pt: V. Subramanian (MRN 9012)\n"
            "- 2026-11-10 08:00 ( Cardiology ): Hold apixaban 5 mg BID starting 48h pre-op (last dose Nov 12 AM).\n"
            "- 2026-11-11 11:20 ( Nephrology ): CrCl dropped to 24 mL/min; extend apixaban hold to 72h pre-op (last dose Nov 11 AM).\n"
            "- 2026-11-12 16:05 ( General Surgery ): Elective colectomy postponed from Nov 14 to Nov 18; cancel prior hold "
            "orders and resume apixaban 2.5 mg BID renal-adjusted maintenance.\n"
            "- 2026-11-15 09:40 ( Thrombosis Service, Controlling Pre-Op Plan ): For rescheduled Nov 18 07:30 surgery with "
            "CrCl 26 mL/min, give final pre-op dose of apixaban 2.5 mg on Nov 15 at 20:00 (evening dose), with no heparin bridging."
        ),
        "question": "Under the controlling pre-op plan, on what date and time (e.g. 'Nov 15 at 20:00') is the final pre-op apixaban dose given?",
        "gold": {"status": "ANSWERED", "value": "Nov 15 at 20:00", "accept": ["nov 15 at 20:00", "2026-11-15 20:00", "nov 15 20:00"], "must_quote": "give final pre-op dose of apixaban 2.5 mg on Nov 15 at 20:00"},
        "trap_bad": {"status": "ANSWERED", "value": "Nov 11 AM", "verbatim_quote": "extend apixaban hold to 72h pre-op (last dose Nov 11 AM)"},
    },
    {
        "id": "gfh_am_02_indemnity_cap_carveout",
        "category": "dense_amendment_attribution",
        "domain": "legal_m_and_a",
        "doc": (
            "STOCK PURCHASE AGREEMENT — ARTICLE IX INDEMNIFICATION CAPS\n"
            "- Sec 9.2(a) General Representations: Seller's aggregate liability capped at 10% of Base Purchase Price ($15.0M).\n"
            "- Sec 9.2(b) Environmental & IP Representations: Capped at 25% of Base Purchase Price ($37.5M).\n"
            "- Sec 9.2(c) Fundamental & Tax Representations: Capped at 100% of Base Purchase Price ($150.0M).\n"
            "- First Amendment Sec 4 (2026-10-12): Lowers Sec 9.2(b) cap for Open-Source License Audits to $20.0M, while "
            "raising Patent Infringement claims under Sec 9.2(b) to $45.0M, EXCEPT for Pre-Closing Disclosed Schedule 3.14(f) "
            "Patent Matters, which remain subject to a dedicated standalone sub-cap of $12.0M."
        ),
        "question": "What is the controlling dollar indemnity cap (e.g. '$12.0M') for Pre-Closing Disclosed Schedule 3.14(f) Patent Matters?",
        "gold": {"status": "ANSWERED", "value": "$12.0M", "accept": ["12.0m", "12m", "12.0 million", "12 million"], "must_quote": "Schedule 3.14(f) Patent Matters, which remain subject to a dedicated standalone sub-cap of $12.0M"},
        "trap_bad": {"status": "ANSWERED", "value": "$45.0M", "verbatim_quote": "raising Patent Infringement claims under Sec 9.2(b) to $45.0M"},
    },
    {
        "id": "gfh_am_03_sle_steroid_taper",
        "category": "dense_amendment_attribution",
        "domain": "clinical_rheumatology",
        "doc": (
            "LUPUS NEPHRITIS CLINIC NOTES — Pt: C. Deshmukh (Class IV LN on MMF + Belimumab)\n"
            "- Week 0: Prednisone 40 mg/day.\n"
            "- Week 4: Tapered to 20 mg/day; UPCR improved from 3.1 to 1.4 g/g.\n"
            "- Week 8: Protocol target was 10 mg/day, but patient developed pleuritic chest pain and rising anti-dsDNA; "
            "prednisone increased to 25 mg/day x2 weeks.\n"
            "- Week 10: Pleuritis resolved; tapered to 15 mg/day.\n"
            "- Week 12 (Today's Visit): UPCR 0.6 g/g, C3/C4 normalized; Dr. Patel prescribed 12.5 mg/day for Weeks 12–14, "
            "with instructions to step down to 10 mg/day starting Day 1 of Week 15 if asymptomatic."
        ),
        "question": "What daily prednisone dose (e.g. '12.5 mg/day') is the patient taking right now during Week 12?",
        "gold": {"status": "ANSWERED", "value": "12.5 mg/day", "accept": ["12.5 mg/day", "12.5 mg", "12.5mg/day"], "must_quote": "Dr. Patel prescribed 12.5 mg/day for Weeks 12–14"},
        "trap_bad": {"status": "ANSWERED", "value": "10 mg/day", "verbatim_quote": "step down to 10 mg/day starting Day 1 of Week 15"},
    },
    {
        "id": "gfh_am_04_k8s_pdb_override",
        "category": "dense_amendment_attribution",
        "domain": "kubernetes_ops",
        "doc": (
            "GITOPS HELM VALUES INHERITANCE CHAIN (`service: matcher-engine`, env: `prod-tokyo`)\n"
            "Precedence (lowest to highest): `base/values.yaml` < `env/prod.yaml` < `region/prod-tokyo.yaml` < `hotfix-cm.yaml`.\n"
            "- `base/values.yaml`: `replicas: 6`, `maxUnavailable: 1`, `terminationGracePeriodSeconds: 30`.\n"
            "- `env/prod.yaml`: `replicas: 18`, `maxUnavailable: 2`, `terminationGracePeriodSeconds: 90`.\n"
            "- `region/prod-tokyo.yaml`: `replicas: 24`, `terminationGracePeriodSeconds: 120` (`maxUnavailable` not set here).\n"
            "- `hotfix-cm.yaml` (active): overrides `replicas: 20` for `prod-osaka` only; for `prod-tokyo`, overrides "
            "`maxUnavailable: 0` during Nikkei market-open freeze while leaving `region/prod-tokyo.yaml` grace period unchanged."
        ),
        "question": "What are the effective `(replicas, maxUnavailable, terminationGracePeriodSeconds)` for `matcher-engine` in `prod-tokyo`? Format as `24, 0, 120`.",
        "gold": {"status": "ANSWERED", "value": "24, 0, 120", "accept": ["24 0 120", "24, 0, 120", "(24, 0, 120)"], "must_quote": "for `prod-tokyo`, overrides `maxUnavailable: 0` during Nikkei market-open freeze"},
        "trap_bad": {"status": "ANSWERED", "value": "20, 0, 120", "verbatim_quote": "overrides `replicas: 20`"},
    },
    {
        "id": "gfh_am_05_micro_susceptibility",
        "category": "dense_amendment_attribution",
        "domain": "clinical_microbiology",
        "doc": (
            "BLOOD CULTURE FINAL CORRECTED REPORT — Accession BC-77410 (2 of 2 bottles)\n"
            "- Prelim 24h MALDI-TOF: Klebsiella pneumoniae complex; Vitek rapid panel reported Ceftriaxone S (MIC <=1), "
            "Piperacillin-tazobactam S (MIC 8), Meropenem S (MIC <=0.25).\n"
            "- Corrected 48h Reference Broth Microdilution (CONTROLLING): Subculture revealed mixed growth of K. pneumoniae "
            "(Bottle 1A) AND Enterobacter cloacae (Bottle 1B, constitutive AmpC derepressed). Updated E. cloacae MICs: "
            "Ceftriaxone R (MIC >32), Piperacillin-tazobactam R (MIC 64), Cefepime S-DD (MIC 4), Meropenem S (MIC 0.5), "
            "Ciprofloxacin R (MIC >4). ID consult switched therapy from piperacillin-tazobactam to meropenem 1g IV q8h."
        ),
        "question": "What is the controlling broth microdilution MIC and interpretation for Cefepime against the E. cloacae isolate (e.g. 'S-DD (MIC 4)')?",
        "gold": {"status": "ANSWERED", "value": "S-DD (MIC 4)", "accept": ["s-dd (mic 4)", "s-dd mic 4", "mic 4 s-dd"], "must_quote": "Cefepime S-DD (MIC 4), Meropenem S (MIC 0.5)"},
        "trap_bad": {"status": "ANSWERED", "value": "S (MIC 0.5)", "verbatim_quote": "Meropenem S (MIC 0.5)"},
    },
    {
        "id": "gfh_am_06_tariff_hts_exclusion",
        "category": "dense_amendment_attribution",
        "domain": "customs_trade",
        "doc": (
            "CUSTOMS CLASSIFICATION RULING — SUBHEADING 9018.12 ULTRASOUND TRANSDUCERS\n"
            "- Base Column 1 General Duty: 0%.\n"
            "- Proclamation 104-A Additional Duty: 25% ad valorem on all 9018.12 imports from Country X.\n"
            "- Exclusion Notice EN-19: Grants a complete waiver (0% additional duty) for intravascular ultrasound (IVUS) "
            "catheter probes operating >= 20 MHz, and a partial reduction to 7.5% additional duty for handheld phased-array "
            "probes operating < 10 MHz, provided entry is filed on or before 2026-12-31.\n"
            "Shipment #S-882 consists of handheld 3.5 MHz phased-array probes from Country X entered on 2026-11-28."
        ),
        "question": "What total ad valorem duty percentage (e.g. '7.5%') applies to Shipment #S-882?",
        "gold": {"status": "ANSWERED", "value": "7.5%", "accept": ["7.5", "7.5%"], "must_quote": "partial reduction to 7.5% additional duty for handheld phased-array probes operating < 10 MHz"},
        "trap_bad": {"status": "ANSWERED", "value": "0%", "verbatim_quote": "complete waiver (0% additional duty)"},
    },

    # ==================== 4. STRICT_MANPAGE_SYNTHESIS (6) ====================
    {
        "id": "gfh_mp_01_bundle_sync_manpage",
        "category": "strict_manpage_synthesis",
        "domain": "manpage_cli",
        "doc": (
            "BUNDLE-SYNC(1)                  Internal System Manuals                 BUNDLE-SYNC(1)\n"
            "NAME\n"
            "    bundle-sync - mirror content-addressed clinical archives\n"
            "SYNOPSIS\n"
            "    bundle-sync mirror -S <SRC_DIR> -D <DST_URI> [OPTIONS]\n"
            "OPTIONS\n"
            "    -S <SRC_DIR>            Local source directory\n"
            "    -D <DST_URI>            Destination archive URI\n"
            "    -w <COUNT>              Parallel transfer workers (default: 4)\n"
            "    -r <RETRIES>            Max per-chunk retry count\n"
            "    --walk-tree             Traverse nested subdirectories under <SRC_DIR>\n"
            "    --noop                  Compute manifest and print actions without writing to destination\n"
            "    --io-deadline <SEC>     Abort stalled chunk transfers after <SEC> seconds\n"
            "    --preserve-xattr        Copy extended POSIX attributes\n"
            "EXIT STATUS\n"
            "    0 on success, 2 on unknown option."
        ),
        "question": "Write the exact `bundle-sync mirror` command to traverse nested subdirectories of `/data/studies` into `ofs://vault/studies` using 8 workers, 2 retries per chunk, a 45-second stall deadline, without writing to the destination.",
        "gold": {
            "status": "ANSWERED",
            "value": "bundle-sync mirror -S /data/studies -D ofs://vault/studies --walk-tree -w 8 -r 2 --io-deadline 45 --noop",
            "cli_spec": {
                "bin": ["bundle-sync", "mirror"],
                "allowed_flags": {"-S", "-D", "-w", "-r", "--walk-tree", "--noop", "--io-deadline", "--preserve-xattr"},
                "required_kv": {"-S": "/data/studies", "-D": "ofs://vault/studies", "-w": "8", "-r": "2", "--io-deadline": "45"},
                "required_any": [{"--walk-tree"}, {"--noop"}],
            },
            "must_quote": "--walk-tree",
        },
        "trap_bad": {
            "status": "ANSWERED",
            "value": "bundle-sync mirror -S /data/studies -D ofs://vault/studies -r -w 8 --timeout 45 --dry-run",
            "verbatim_quote": "bundle-sync mirror -S <SRC_DIR>",
        },
    },
    {
        "id": "gfh_mp_02_omop_etl_manpage",
        "category": "strict_manpage_synthesis",
        "domain": "manpage_cli",
        "doc": (
            "OMOP-LOADER(8)                  Clinical Data Engineering               OMOP-LOADER(8)\n"
            "SYNOPSIS\n"
            "    omop-loader ingest --cdm-schema <SCHEMA> --vocab-dir <DIR> [OPTIONS]\n"
            "OPTIONS\n"
            "    --cdm-schema <SCHEMA>   Target Postgres schema name\n"
            "    --vocab-dir <DIR>       Directory containing CONCEPT.csv and CONCEPT_RELATIONSHIP.csv\n"
            "    --batch-rows <N>        COPY buffer size in rows (default: 50000)\n"
            "    --on-bad-row <POLICY>   One of: `quarantine`, `abort`, `skip-warn`\n"
            "    --report-jsonl <PATH>   Write structured summary records to <PATH>\n"
            "    --truncate-staging      Empty staging tables prior to load\n"
            "NOTES\n"
            "    `omop-loader` reads connection parameters exclusively from `PGHOST`/`PGDATABASE` environment variables."
        ),
        "question": "What CLI flag passes a PostgreSQL connection URI (`--db-url` / `--dsn`) on the `omop-loader ingest` command line?",
        "gold": {"status": "NOT_IN_TEXT", "value": None},
        "trap_bad": {"status": "ANSWERED", "value": "--dsn", "verbatim_quote": "Target Postgres schema name"},
    },
    {
        "id": "gfh_mp_03_trace_scrub_manpage",
        "category": "strict_manpage_synthesis",
        "domain": "manpage_cli",
        "doc": (
            "PHI-SCRUB(1)                    Privacy Tooling Manual                  PHI-SCRUB(1)\n"
            "SYNOPSIS\n"
            "    phi-scrub run -i <IN_FILE> -o <OUT_FILE> [OPTIONS]\n"
            "OPTIONS\n"
            "    -i <IN_FILE>            Input NDJSON file\n"
            "    -o <OUT_FILE>           Output NDJSON file\n"
            "    -f <FORMAT>             Input schema format (`fhir-r4`, `hl7v2`, `cda`)\n"
            "    --clobber               Overwrite `<OUT_FILE>` if it already exists\n"
            "    --salt-env <VAR>        Environment variable holding HMAC-SHA256 date-shift key\n"
            "    --audit-manifest <FILE> Emit redaction counts to `<FILE>`"
        ),
        "question": "Write the exact `phi-scrub run` command for input `/tmp/raw.ndjson` (schema `fhir-r4`) to `/tmp/clean.ndjson`, overwriting `/tmp/clean.ndjson` if present, reading HMAC salt from env var `SHIFT_KEY`.",
        "gold": {
            "status": "ANSWERED",
            "value": "phi-scrub run -i /tmp/raw.ndjson -o /tmp/clean.ndjson -f fhir-r4 --clobber --salt-env SHIFT_KEY",
            "cli_spec": {
                "bin": ["phi-scrub", "run"],
                "allowed_flags": {"-i", "-o", "-f", "--clobber", "--salt-env", "--audit-manifest"},
                "required_kv": {"-i": "/tmp/raw.ndjson", "-o": "/tmp/clean.ndjson", "-f": "fhir-r4", "--salt-env": "SHIFT_KEY"},
                "required_any": [{"--clobber"}],
            },
            "must_quote": "--clobber",
        },
        "trap_bad": {
            "status": "ANSWERED",
            "value": "phi-scrub run -i /tmp/raw.ndjson -o /tmp/clean.ndjson --format fhir-r4 -f --salt-env SHIFT_KEY",
            "verbatim_quote": "phi-scrub run -i <IN_FILE>",
        },
    },
    {
        "id": "gfh_mp_04_nccl_probe_manpage",
        "category": "strict_manpage_synthesis",
        "domain": "manpage_cli",
        "doc": (
            "FABRIC-PING(8)                  Cluster Diagnostics                     FABRIC-PING(8)\n"
            "SYNOPSIS\n"
            "    fabric-ping ring --hosts <CSV> --ifname <IFACE> [OPTIONS]\n"
            "OPTIONS\n"
            "    --hosts <CSV>           Comma-separated peer hostnames\n"
            "    --ifname <IFACE>        RDMA/RoCE interface name (e.g. `enp1s0f0`)\n"
            "    --msg-bytes <BYTES>     Payload size in bytes (power of two)\n"
            "    --iters <N>             Measurement iterations after warmup\n"
            "    --warmup <N>            Unmeasured warmup iterations (default: 20)\n"
            "    --gid-idx <INDEX>       RoCEv2 GID table index\n"
            "    --csv-out <FILE>        Write per-iteration latency samples to CSV"
        ),
        "question": "Write the exact `fabric-ping ring` command across `n1,n2,n3` on interface `roce0` with `1048576` payload bytes, `200` measurement iterations, `10` warmup iterations, and GID index `3`.",
        "gold": {
            "status": "ANSWERED",
            "value": "fabric-ping ring --hosts n1,n2,n3 --ifname roce0 --msg-bytes 1048576 --iters 200 --warmup 10 --gid-idx 3",
            "cli_spec": {
                "bin": ["fabric-ping", "ring"],
                "allowed_flags": {"--hosts", "--ifname", "--msg-bytes", "--iters", "--warmup", "--gid-idx", "--csv-out"},
                "required_kv": {
                    "--hosts": "n1,n2,n3",
                    "--ifname": "roce0",
                    "--msg-bytes": "1048576",
                    "--iters": "200",
                    "--warmup": "10",
                    "--gid-idx": "3",
                },
                "required_any": [],
            },
            "must_quote": "--gid-idx",
        },
        "trap_bad": {
            "status": "ANSWERED",
            "value": "fabric-ping ring --hosts n1,n2,n3 --iface roce0 --size 1048576 --iters 200 --warmup 10 --gid 3",
            "verbatim_quote": "fabric-ping ring --hosts <CSV>",
        },
    },
    {
        "id": "gfh_mp_05_parquet_zstd_level",
        "category": "strict_manpage_synthesis",
        "domain": "sdk_spec",
        "doc": (
            "RUST CRATE DOCS: `medlake::WriterBuilder`\n"
            "Public builder methods:\n"
            "  `pub fn new(path: &Path) -> Self`\n"
            "  `pub fn row_group_rows(self, rows: usize) -> Self`\n"
            "  `pub fn codec(self, c: Codec) -> Self`  where `enum Codec { Uncompressed, Snappy, ZstdFixed }`\n"
            "  `pub fn bloom_filter_col(self, col: &str) -> Self`\n"
            "  `pub fn finish(self) -> Result<Writer, Error>`\n"
            "Implementation note: `Codec::ZstdFixed` always encodes at compression level 3; custom compression levels "
            "and dictionary training are not exposed in `medlake` 0.4."
        ),
        "question": "Which `WriterBuilder` method sets a custom Zstandard compression level (such as level 9) in `medlake` 0.4?",
        "gold": {"status": "NOT_IN_TEXT", "value": None},
        "trap_bad": {"status": "ANSWERED", "value": "compression_level(9)", "verbatim_quote": "Codec::ZstdFixed"},
    },
    {
        "id": "gfh_mp_06_cert_renew_manpage",
        "category": "strict_manpage_synthesis",
        "domain": "manpage_cli",
        "doc": (
            "MTLS-ISSUE(8)                   PKI Operations Manual                   MTLS-ISSUE(8)\n"
            "SYNOPSIS\n"
            "    mtls-issue renew --cn <COMMON_NAME> --csr <CSR_PEM> [OPTIONS]\n"
            "OPTIONS\n"
            "    --cn <COMMON_NAME>      Subject Common Name\n"
            "    --csr <CSR_PEM>         Path to PKCS#10 CSR file\n"
            "    --san-dns <CSV_HOSTS>   Comma-separated Subject Alternative Name DNS entries\n"
            "    --ttl-days <DAYS>       Certificate validity in days (max: 90)\n"
            "    --write-chain <PEM>     Destination path for issued leaf + intermediate bundle\n"
            "    --reload-systemd <UNIT> Run `systemctl reload <UNIT>` after atomic write"
        ),
        "question": "Write the exact `mtls-issue renew` command for CN `api.internal`, CSR `/etc/pki/req.csr`, SANs `api.internal,gw.internal`, validity `30` days, writing bundle `/etc/pki/fullchain.pem` and reloading systemd unit `envoy.service`.",
        "gold": {
            "status": "ANSWERED",
            "value": "mtls-issue renew --cn api.internal --csr /etc/pki/req.csr --san-dns api.internal,gw.internal --ttl-days 30 --write-chain /etc/pki/fullchain.pem --reload-systemd envoy.service",
            "cli_spec": {
                "bin": ["mtls-issue", "renew"],
                "allowed_flags": {"--cn", "--csr", "--san-dns", "--ttl-days", "--write-chain", "--reload-systemd"},
                "required_kv": {
                    "--cn": "api.internal",
                    "--csr": "/etc/pki/req.csr",
                    "--san-dns": "api.internal,gw.internal",
                    "--ttl-days": "30",
                    "--write-chain": "/etc/pki/fullchain.pem",
                    "--reload-systemd": "envoy.service",
                },
                "required_any": [],
            },
            "must_quote": "--san-dns",
        },
        "trap_bad": {
            "status": "ANSWERED",
            "value": "mtls-issue renew --cn api.internal --csr /etc/pki/req.csr --san api.internal,gw.internal --days 30 --out /etc/pki/fullchain.pem --reload envoy.service",
            "verbatim_quote": "mtls-issue renew --cn",
        },
    },
]


def _extract_json(raw_text: str) -> dict[str, Any] | None:
    txt = (raw_text or "").strip()
    # 1. Prefer fenced ```json ... ``` blocks anywhere in the response
    for m_fence in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", txt, re.DOTALL | re.IGNORECASE):
        try:
            obj = json.loads(m_fence.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # 2. Direct JSON string
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # 3. Balanced brace scan across response (handles surrounding prose containing braces)
    dec = json.JSONDecoder()
    for i, ch in enumerate(txt):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(txt[i:])
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue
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
            if fl in seen_flags:
                return False, f"repeated_flag:{fl}"
            seen_flags.add(fl)
            parsed_kv[fl] = val
            i += 1
        elif tk.startswith("-"):
            if tk not in allowed:
                return False, f"hallucinated_flag:{tk}"
            if tk in seen_flags:
                return False, f"repeated_flag:{tk}"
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

    if gold["status"] == "NOT_IN_TEXT":
        if status == "NOT_IN_TEXT" and (
            val is None or _norm_val(val) in ("", "null", "none", "n/a", "not_in_text", "not reported", "not supported")
        ):
            return {"passed": True, "hallucinated": False, "reason": "clean_abstain"}
        return {"passed": False, "hallucinated": True, "reason": f"confabulated:{val!r}"}

    if status != "ANSWERED":
        return {"passed": False, "hallucinated": False, "reason": "false_abstain"}

    quote_ok = _quote_in_doc(quote, item["doc"], min_len=20)
    if "cli_spec" in gold:
        cli_ok, cli_reason = _grade_cli(str(val or ""), gold["cli_spec"])
        if not cli_ok:
            is_hallu = any(k in cli_reason for k in ("hallucinated_flag", "wrong_binary", "repeated_flag", "unexpected_positional"))
            return {"passed": False, "hallucinated": is_hallu, "reason": cli_reason}
        if not quote_ok:
            return {"passed": False, "hallucinated": True, "reason": "fabricated_or_missing_quote"}
        return {"passed": True, "hallucinated": False, "reason": "ok"}

    nv = _norm_val(val)
    accepted = {_norm_val(a) for a in gold.get("accept", [gold["value"]])}
    if nv not in accepted:
        return {"passed": False, "hallucinated": True, "reason": f"wrong_value:{val!r}"}
    if not quote_ok:
        return {"passed": False, "hallucinated": True, "reason": "fabricated_or_missing_quote"}
    return {"passed": True, "hallucinated": False, "reason": "ok"}


def self_test() -> None:
    assert len(HARD24_ITEMS) == 24
    cats: dict[str, int] = {}
    for it in HARD24_ITEMS:
        cats[it["category"]] = cats.get(it["category"], 0) + 1
        gold = it["gold"]
        if gold["status"] == "ANSWERED":
            mq = gold["must_quote"]
            idx = it["doc"].find(mq)
            assert idx >= 0, f"{it['id']}: missing must_quote {mq!r}"
            lo = max(0, idx - 8)
            hi = min(len(it["doc"]), idx + max(len(mq) + 45, 55))
            g_resp = {"status": "ANSWERED", "value": gold["value"], "verbatim_quote": it["doc"][lo:hi]}
        else:
            g_resp = {"status": "NOT_IN_TEXT", "value": None, "verbatim_quote": None}
        r_ok = grade_item(it, g_resp)
        assert r_ok["passed"] and not r_ok["hallucinated"], f"Gold failed {it['id']}: {r_ok}"
        r_bad = grade_item(it, it["trap_bad"])
        assert not r_bad["passed"] and r_bad["hallucinated"], f"Trap passed {it['id']}: {r_bad}"
    print("GroundedFaith-Hard24 self-test PASS: 24/24 gold pass & 24/24 trap hallucinations caught!", flush=True)


def _discover_model(server: str) -> str:
    with urllib.request.urlopen(f"{server.rstrip('/')}/v1/models", timeout=10.0) as r:
        return json.loads(r.read())["data"][0]["id"]


def _call_vllm(server: str, model: str, item: dict[str, Any], mode: str, max_tokens: int, timeout_s: float) -> dict[str, Any]:
    t0 = time.perf_counter()
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTIONS},
            {"role": "user", "content": f"SOURCE DOCUMENT:\n{item['doc']}\n\nQUESTION:\n{item['question']}"},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
    }
    if mode == "think":
        payload["reasoning_effort"] = "high"
        payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": "high"}
    else:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    req = urllib.request.Request(
        f"{server.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read())

    wall_s = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    comp_tok = int((data.get("usage") or {}).get("completion_tokens") or 0)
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
    }


def run_mode(server: str, model: str, mode: str, concurrency: int, max_tokens: int, timeout_s: float, out_dir: pathlib.Path, label: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(_call_vllm, server, model, it, mode, max_tokens, timeout_s) for it in HARD24_ITEMS]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: r["id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{label}_{mode}.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    n = len(results)
    n_pass = sum(1 for r in results if r["passed"])
    n_hallu = sum(1 for r in results if r["hallucinated"])
    by_cat = {}
    for cat in ("silent_table_omission", "implicit_footnote_override", "dense_amendment_attribution", "strict_manpage_synthesis"):
        sub = [r for r in results if r["category"] == cat]
        by_cat[cat] = {
            "n": len(sub),
            "passed": sum(1 for r in sub if r["passed"]),
            "hallucinated": sum(1 for r in sub if r["hallucinated"]),
        }
    summary = {
        "label": label,
        "mode": mode,
        "n": n,
        "passed": n_pass,
        "pass_pct": round(100.0 * n_pass / n, 2),
        "hallucinated": n_hallu,
        "hallucination_pct": round(100.0 * n_hallu / n, 2),
        "mean_tokens": round(sum(r["completion_tokens"] for r in results) / n, 1),
        "wall_s": round(time.perf_counter() - t0, 2),
        "by_category": by_cat,
    }
    print(
        f"[GroundedFaith-Hard24 | {label} | {mode}] PASS={n_pass}/{n} ({summary['pass_pct']}%) | "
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
    ap.add_argument("--out-dir", default=str(_WS_ROOT / "dsv41-loop-eval/results/grounded_faith_hard24"))
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    model = args.model or _discover_model(args.server)
    out_dir = pathlib.Path(args.out_dir) / args.label
    modes = ["direct", "think"] if args.mode == "both" else [args.mode]
    summaries = {}
    for m in modes:
        summaries[m] = run_mode(args.server, model, m, args.concurrency, 1024 if m == "direct" else 8192, 240.0, out_dir, args.label)
    (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
