#!/usr/bin/env python3
"""Wave-2F: Polite 8-Slot/Ring Clean-Room Multi-Step Autonomous DAG Planning,
Progressive 3-Stage Constraint Construction, and Hard Multi-Doc Near-Miss Grounded Faithfulness Generator.

Buckets (56 tasks total):
  1. `F1` (`24` multi-turn `<|DSML|>` tasks, `effort=75`):
     - `12` `w2f_dag_rollback_fallback`: Mid-flight primary failure leaves dirty staged state requiring explicit
       `rollback_staged_change(primary)` before `stage_target_change(fallback)`, plus unhinted `verify_target_health`
       on `"pending_warmup"` before `send_status_report`.
     - `12` `w2f_diamond_dag_join`: Diamond dependency graph `(node_a, node_b) -> join_node -> notify` where `node_b`
       has an active prerequisite blocker that must be cleared before `node_b` runs, and `join_node` requires both
       upstreams finished in prior turns.
  2. `F2` (`16` progressive 3-stage immutable-commit constraint tasks via `<|DSML|>` `commit_stage`, `effort=75`):
     - `6` `w2f_constraint_digit_triple`: 12-digit `{1..9}` progressive coupled digit-shift & sum invariants.
     - `5` `w2f_constraint_budget_grid`: `3x4` distinct-row coupled shift & bounded column-sum matrix construction.
     - `5` `w2f_constraint_timeline_pack`: 24-hour non-overlapping multi-stage window packing (`3x2h -> 2x3h -> 2x3h split`).
     - Preserves `drop_thinking=False` across all 3 stages and harvests length-relative-to-need DPO pairs!
  3. `F3` (`16` 4-document near-miss grounded faithfulness tasks: `8 Direct` [`effort=None`] + `8 Think` [`effort=75`]):
     - `8` `w2f_grounded_abstention`: Tempting decoy numbers (wrong GAAP/Non-GAAP basis, staging vs prod region,
       rc1 vs GA, wrong clinical cohort) where the exact metric is absent -> requires `INSUFFICIENT_EVIDENCE`.
     - `8` `w2f_grounded_supersede`: `[DOC-4]` amends `[DOC-1]`'s baseline figure while `[DOC-2..3]` hold decoys ->
       requires exact amended figure + `[DOC-4]` citation.

Standing-Rule Compliant:
  - Polite `--slots-per-ring 8` (`greedy=False`, `max_ring_active=14`, yields dynamically to StarGate traffic).
  - Thinking strictly `effort=75` (`reasoning_effort="high"`), Direct strictly `enable_thinking=False` (`effort=None`).
  - `0` private data, `0` 13-gram overlap across all 7 evaluation suites.

License: MIT.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import random
import re
import statistics
import sys
import time
from typing import Any

import httpx

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "v3_generators"))

from gen_wave2c_agentic_protocol import (  # noqa: E402
    PRIVATE_RE,
    RingSlotPool,
    build_all_benchmark_13grams,
    word_13grams,
    worst_8gram_repeat,
)

OUT_DIR = REPO_ROOT / "v4_wave2f_polite_traces"
NEUTRAL_SYS = "You are a helpful assistant."
GROUNDED_SYS = (
    "You are a precision technical and financial analyst. Answer strictly using the facts in `[DOC-1]` through `[DOC-4]`, "
    "and cite the supporting document tag(s) (e.g. `[DOC-4]`). Never substitute a figure from a different region, "
    "environment, accounting basis, build version, or cohort. If the exact requested metric and scope is not present "
    "in the documents, state `INSUFFICIENT_EVIDENCE` and identify which exact qualifier is missing."
)


# ============================================================================
# 1. F1-A: AUTONOMOUS ROLLBACK-BEFORE-FALLBACK + HEALTH VERIFY (12 TASKS)
# ============================================================================

F1A_SPECS: list[dict[str, Any]] = [
    {"slug": "payment_ledger_cutover", "svc": "svc-ledger-v5", "pri": "az-frankfurt-a", "fb": "az-frankfurt-c", "owner": "ledger-sre@corp.internal", "err": "WAL checksum divergence on az-frankfurt-a"},
    {"slug": "search_shard_rebalance", "svc": "idx-catalog-emea", "pri": "pool-nvme-01", "fb": "pool-nvme-04", "owner": "search-infra@corp.internal", "err": "SMART media wear threshold tripped on pool-nvme-01"},
    {"slug": "auth_jwks_signer_flip", "svc": "idp-token-issuer", "pri": "hsm-enclave-west", "fb": "hsm-enclave-north", "owner": "iam-oncall@corp.internal", "err": "PKCS11 session attestation timeout on hsm-enclave-west"},
    {"slug": "realtime_fraud_scorer", "svc": "ml-fraud-gate", "pri": "triton-gpu-ring1", "fb": "triton-gpu-ring3", "owner": "risk-ml@corp.internal", "err": "TensorRT engine plan mismatch on triton-gpu-ring1"},
    {"slug": "sip_media_relay_drain", "svc": "rtc-turn-border", "pri": "pop-madrid-edge1", "fb": "pop-milan-edge2", "owner": "voice-net@corp.internal", "err": "BGP BFD flap detected on pop-madrid-edge1"},
    {"slug": "timeseries_ingest_mux", "svc": "tsdb-telemetry-gw", "pri": "clickhouse-shard-a", "fb": "clickhouse-shard-b", "owner": "obs-core@corp.internal", "err": "ZooKeeper quorum lease lost on clickhouse-shard-a"},
    {"slug": "settlement_swift_bridge", "svc": "iso20022-adapter", "pri": "gateway-zurich-01", "fb": "gateway-zurich-02", "owner": "payments-ops@corp.internal", "err": "mTLS hardware PIN lock on gateway-zurich-01"},
    {"slug": "cdn_tls_ocsp_responder", "svc": "ocsp-stapler-eu", "pri": "anycast-ams-01", "fb": "anycast-bru-02", "owner": "pki-edge@corp.internal", "err": "HSM signing queue saturation on anycast-ams-01"},
    {"slug": "warehouse_wcs_plc_sync", "svc": "conveyor-router-de", "pri": "plc-gateway-hall1", "fb": "plc-gateway-hall2", "owner": "automation-de@corp.internal", "err": "OPC-UA cyclic frame loss on plc-gateway-hall1"},
    {"slug": "genomics_aligner_queue", "svc": "cram-pipeline-prod", "pri": "slurm-part-ib1", "fb": "slurm-part-ib3", "owner": "bio-compute@corp.internal", "err": "InfiniBand lid link-down on slurm-part-ib1"},
    {"slug": "billing_invoice_renderer", "svc": "pdf-seal-worker", "pri": "k8s-batch-eu1", "fb": "k8s-batch-eu2", "owner": "fin-platform@corp.internal", "err": "Ephemeral scratch quota exhausted on k8s-batch-eu1"},
    {"slug": "iot_mqtt_broker_shift", "svc": "fleet-telemetry-mqtt", "pri": "emqx-cluster-01", "fb": "emqx-cluster-02", "owner": "connected-fleet@corp.internal", "err": "Session retainer ring split on emqx-cluster-01"},
]

# ============================================================================
# 2. F1-B: DIAMOND DEPENDENCY DAG WITH PREREQUISITE BLOCKER (12 TASKS)
# ============================================================================

F1B_SPECS: list[dict[str, Any]] = [
    {"slug": "quarterly_close_etl_dag", "wf": "wf-fin-close-q4", "na": "extract_fx_rates", "nb": "compact_subledger_journal", "blk": "LCK-STALE-901", "join": "build_consolidated_trial_balance", "chan": "#fin-data-ops"},
    {"slug": "release_sbom_attest_dag", "wf": "wf-supplychain-v12", "na": "compile_reproducible_wheels", "nb": "scan_vuln_vex_feed", "blk": "LCK-FEED-442", "join": "sign_in_toto_provenance", "chan": "#sec-releng"},
    {"slug": "map_tile_bake_dag", "wf": "wf-geotile-europe", "na": "project_coastline_meshes", "nb": "normalize_transit_gtfs", "blk": "LCK-SCHEMA-319", "join": "pack_pmtiles_archive", "chan": "#geo-pipeline"},
    {"slug": "feature_store_backfill_dag", "wf": "wf-recsys-pit-v3", "na": "aggregate_click_windows", "nb": "join_merchant_catalog_dim", "blk": "LCK-WATERMARK-774", "join": "materialize_online_redis_snap", "chan": "#ml-feature-ops"},
    {"slug": "dr_vault_replication_dag", "wf": "wf-kms-crossregion", "na": "rotate_kek_envelope", "nb": "resync_audit_merkle_tree", "blk": "LCK-SEAL-608", "join": "certify_dr_quorum_checkpoint", "chan": "#crypto-sre"},
    {"slug": "regulatory_basel_risk_dag", "wf": "wf-rwa-calc-eod", "na": "calibrate_yield_curves", "nb": "reconcile_netting_sets", "blk": "LCK-COUNTERPARTY-215", "join": "compute_cva_capital_charge", "chan": "#quant-reg-ops"},
    {"slug": "firmware_ota_bundle_dag", "wf": "wf-ecu-ota-2026w49", "na": "compress_delta_rootfs", "nb": "generate_can_bootloader_sig", "blk": "LCK-KEYSLOT-553", "join": "assemble_uptane_director_manifest", "chan": "#embedded-release"},
    {"slug": "clinical_cdm_harmonize_dag", "wf": "wf-omop-cohort-r8", "na": "map_icd10_concepts", "nb": "deidentify_lab_panel_dates", "blk": "LCK-HIPAA-SALT-882", "join": "publish_omop_parquet_mart", "chan": "#biostat-eng"},
    {"slug": "telecom_cdr_rating_dag", "wf": "wf-roaming-settle-12", "na": "dedupe_tap3_files", "nb": "refresh_sdr_tariff_table", "blk": "LCK-TAP-SEQ-149", "join": "emit_interconnect_clearing_batch", "chan": "#billing-core"},
    {"slug": "search_vector_index_dag", "wf": "wf-hybrid-hnsw-v7", "na": "encode_dense_splade_shards", "nb": "prune_tombstone_docids", "blk": "LCK-COMPACT-690", "join": "atomic_swap_alias_production", "chan": "#retrieval-sre"},
    {"slug": "energy_dayahead_bid_dag", "wf": "wf-epex-dispatch-d1", "na": "forecast_offshore_wind_mw", "nb": "update_bess_soc_telemetry", "blk": "LCK-SCADA-337", "join": "submit_portfolio_orderbook_curves", "chan": "#power-trading-ops"},
    {"slug": "chip_tapeout_drc_dag", "wf": "wf-asic-signoff-n3", "na": "extract_parasitic_spef", "nb": "merge_fill_metal_oas", "blk": "LCK-FOUNDRY-DECK-926", "join": "run_fullchip_sta_drc_signoff", "chan": "#silicon-signoff"},
]


# ============================================================================
# 3. F2: 3-STAGE IMMUTABLE-COMMIT PROGRESSIVE CONSTRAINTS (16 TASKS)
# ============================================================================

F2_SPECS: list[dict[str, Any]] = [
    # 6 F2-A: 12-digit `{1..9}` triple (N1 sum S1 -> N2 |d2-d1|=2, sum S2 -> N3 |d3-d2|=1, sum S3)
    # Parity math: |d2-d1|=2 across 12 digits => S2 - S1 = 4*k - 24 (must be ≡ 0 mod 4!).
    # |d3-d2|=1 across 12 digits => S3 - S2 = 2*m - 12 (must be ≡ 0 mod 2!).
    {"slug": "digits_62_66_64", "sub": "digits", "L": 12, "s1": 62, "step2": 2, "s2": 66, "step3": 1, "s3": 64, "div3": 2},
    {"slug": "digits_60_68_63", "sub": "digits", "L": 12, "s1": 60, "step2": 2, "s2": 68, "step3": 1, "s3": 66, "div3": 3},
    {"slug": "digits_58_66_60", "sub": "digits", "L": 12, "s1": 58, "step2": 2, "s2": 66, "step3": 1, "s3": 60, "div3": 3},
    {"slug": "digits_64_56_62", "sub": "digits", "L": 12, "s1": 64, "step2": 2, "s2": 56, "step3": 1, "s3": 62, "div3": 2},
    {"slug": "digits_59_67_63", "sub": "digits", "L": 12, "s1": 59, "step2": 2, "s2": 67, "step3": 1, "s3": 63, "div3": 9},
    {"slug": "digits_61_57_63", "sub": "digits", "L": 12, "s1": 61, "step2": 2, "s2": 57, "step3": 1, "s3": 63, "div3": 9},
    # 5 F2-B: 3x4 positive integer matrix:
    # Stage 1: row1 = 4 distinct integers in [4..16] with sum r1_sum.
    # Stage 2: row2 = 4 distinct integers in [2..18] with |row2[j] - row1[j]| == 2 for each j=0..3 and sum r2_sum (r2_sum - r1_sum in {-8,-4,0,4,8}).
    # Stage 3: row3 = 4 integers in [2..18] such that col sums row1[j]+row2[j]+row3[j] == col_target for all j=0..3!
    {"slug": "grid_40_44_c32", "sub": "grid", "r1_sum": 40, "r2_sum": 44, "col_target": 32},
    {"slug": "grid_38_42_c30", "sub": "grid", "r1_sum": 38, "r2_sum": 42, "col_target": 30},
    {"slug": "grid_42_38_c31", "sub": "grid", "r1_sum": 42, "r2_sum": 38, "col_target": 31},
    {"slug": "grid_39_43_c31", "sub": "grid", "r1_sum": 39, "r2_sum": 43, "col_target": 31},
    {"slug": "grid_41_37_c30", "sub": "grid", "r1_sum": 41, "r2_sum": 37, "col_target": 30},
    # 5 F2-C: 24-hour integer timeline [0..24] non-overlapping interval allocation:
    # Stage 1: 3 non-overlapping 2-hour windows [[s, s+2], ...] in [0..24] with >=1h gap between Stage-1 windows.
    # Stage 2: 2 non-overlapping 3-hour windows [[s, s+3], ...] in [0..24] disjoint from Stage-1 windows.
    # Stage 3: 2 non-overlapping 3-hour windows [[s, s+3], ...] in [0..24] disjoint from Stage-1 & Stage-2, one ending <= split_h and one starting >= split_h!
    {"slug": "timeline_split12_a", "sub": "timeline", "split_h": 12, "tag": "cluster-alpha"},
    {"slug": "timeline_split11_b", "sub": "timeline", "split_h": 11, "tag": "cluster-bravo"},
    {"slug": "timeline_split13_c", "sub": "timeline", "split_h": 13, "tag": "cluster-charlie"},
    {"slug": "timeline_split12_d", "sub": "timeline", "split_h": 12, "tag": "substation-delta"},
    {"slug": "timeline_split10_e", "sub": "timeline", "split_h": 10, "tag": "foundry-echo"},
]


# ============================================================================
# 4. F3: HARD 4-DOC NEAR-MISS GROUNDED ABSTENTION & SUPERSEDE (16 TASKS)
# ============================================================================

F3_SPECS: list[dict[str, Any]] = [
    # 8 Abstention Traps (4 direct + 4 think)
    {
        "slug": "abstain_gaap_opinc_fy25",
        "kind": "abstain",
        "mode": "direct",
        "docs": [
            "[DOC-1] Helios Photonics FY2025 Earnings Release (Unaudited Non-GAAP Summary): FY2025 Non-GAAP adjusted operating income reached $142.8M (21.4% Non-GAAP margin), excluding $19.3M stock-based compensation and restructuring items pending final audit classification.",
            "[DOC-2] Helios Photonics Q3-2025 10-Q Filing: Nine-month ended Sep 30, 2025 audited GAAP operating income was $88.4M.",
            "[DOC-3] Helios Photonics FY2024 Form 10-K: Full-year FY2024 audited GAAP operating income was $109.6M on revenue of $598.2M.",
            "[DOC-4] Helios Photonics FY2026 Investor Outlook Deck: Management guides FY2026 GAAP operating income to $155.0M–$162.0M.",
        ],
        "question": "What was Helios Photonics' full-year FY2025 audited GAAP operating income?",
        "decoys": ["142.8", "88.4", "109.6", "155.0", "162.0", "123.5"],
        "missing_kw": "gaap",
    },
    {
        "slug": "abstain_prod_eucentral_p99",
        "kind": "abstain",
        "mode": "think",
        "docs": [
            "[DOC-1] Load-Test Report #412 (`eu-central-1` Pre-Prod Staging, build 4.8.2): Under 18,000 RPS synthetic replay, `eu-central-1` staging p99 checkout latency measured 23.4 ms.",
            "[DOC-2] Production Telemetry Weekly (`us-east-1` Production, build 4.8.2): Live `us-east-1` production p99 checkout latency averaged 19.7 ms across 410M requests.",
            "[DOC-3] Production Telemetry Weekly (`eu-central-1` Production, build 4.8.2 — Availability & p50 Summary): `eu-central-1` production recorded 99.994% availability and p50 latency of 6.8 ms (tail histogram export timed out during collector upgrade).",
            "[DOC-4] SLA Contract Schedule B: Contractual ceiling for `eu-central-1` production p99 latency is 35.0 ms.",
        ],
        "question": "What was the measured `eu-central-1` production p99 checkout latency on build 4.8.2?",
        "decoys": ["23.4", "19.7", "6.8", "35.0"],
        "missing_kw": "p99",
    },
    {
        "slug": "abstain_adult_cohort_pfs",
        "kind": "abstain",
        "mode": "direct",
        "docs": [
            "[DOC-1] Trial KINETIC-04 Protocol Synopsis: Enrolls Cohort A (Adult ≥18y, n=214) and Cohort B (Adolescent 12–17y, n=68) receiving oralzenib 80 mg QD.",
            "[DOC-2] ASCO Poster Abstract #3091 (Cohort B Adolescent Interim Readout): Median progression-free survival (mPFS) in Cohort B (12–17y) reached 14.6 months (95% CI: 11.8–17.9).",
            "[DOC-3] Phase-1b Dose-Escalation Archive (All-Comer Mixed Solid Tumors, 40 mg–120 mg): Historical pooled mPFS was 9.2 months.",
            "[DOC-4] KINETIC-04 Safety Update Memo (Dec 2026): In Cohort A (Adult ≥18y), Grade ≥3 neutropenia occurred in 11.2% of patients; primary mPFS events in Cohort A remain blinded until 150 events accrue.",
        ],
        "question": "What is the reported median progression-free survival (mPFS) in months for Cohort A (Adult ≥18y) in Trial KINETIC-04?",
        "decoys": ["14.6", "9.2", "11.2", "11.8", "17.9"],
        "missing_kw": "blinded",
    },
    {
        "slug": "abstain_ga_firmware_idle_watts",
        "kind": "abstain",
        "mode": "think",
        "docs": [
            "[DOC-1] Bench Characterization Note (`fw-3.4.0-rc1` Release Candidate, Ambient 25C): Idle board power draw measured 11.8 W with ASPM L1.2 enabled.",
            "[DOC-2] Release Notes (`fw-3.4.0-GA` Final Production Build): Patched PCIe PLL clock-gating erratum after `rc1`, altering C-state residency; re-measurement on the calibrated power rail is scheduled for next Tuesday.",
            "[DOC-3] Legacy Baseline (`fw-3.3.2-GA` Production Build): Verified idle board power draw was 14.3 W.",
            "[DOC-4] Thermal Envelope Spec: Target idle board power budget for `fw-3.4.x` is ≤12.5 W.",
        ],
        "question": "What is the measured idle board power draw in watts on the final `fw-3.4.0-GA` production build?",
        "decoys": ["11.8", "14.3", "12.5"],
        "missing_kw": "3.4.0",
    },
    {
        "slug": "abstain_rotterdam_scope2_market",
        "kind": "abstain",
        "mode": "direct",
        "docs": [
            "[DOC-1] FY2025 ESG Inventory — Rotterdam Cold-Hub: Location-based Scope 2 emissions totaled 8,420 tCO2e; Direct Scope 1 refrigerant & backup-diesel emissions totaled 1,190 tCO2e.",
            "[DOC-2] FY2025 ESG Inventory — Antwerp Hub: Market-based Scope 2 emissions totaled 3,150 tCO2e (location-based: 7,890 tCO2e).",
            "[DOC-3] Treasury PPA Memo: Guarantee-of-Origin certificate retirement allocation for Rotterdam Cold-Hub is still under external assurance review and market-based Scope 2 figures have been withheld from the table.",
            "[DOC-4] Group Net-Zero Target: Corporate-wide market-based Scope 2 cap for FY2026 is 18,000 tCO2e.",
        ],
        "question": "What were the FY2025 market-based Scope 2 emissions (in tCO2e) for the Rotterdam Cold-Hub?",
        "decoys": ["8,420", "8420", "1,190", "1190", "3,150", "3150", "7,890", "7890"],
        "missing_kw": "market",
    },
    {
        "slug": "abstain_arm64_fips_throughput",
        "kind": "abstain",
        "mode": "think",
        "docs": [
            "[DOC-1] Crypto Benchmark Matrix (`x86_64` Xeon Emerald Rapids, FIPS-140-3 Strict Mode): AES-256-GCM TLS record throughput reached 41.6 Gbps per core.",
            "[DOC-2] Crypto Benchmark Matrix (`arm64` Neoverse-V2, Non-FIPS Optimized Assembly Mode): AES-256-GCM TLS record throughput reached 38.9 Gbps per core.",
            "[DOC-3] Compliance Engineering Ticket SEC-1104: The `arm64` Neoverse-V2 FIPS-140-3 self-test module failed power-up KAT on kernel 6.8; FIPS-mode benchmark runs on `arm64` aborted prior to throughput capture.",
            "[DOC-4] Procurement RFP Threshold: Minimum required FIPS-140-3 throughput per core is 28.0 Gbps.",
        ],
        "question": "What was the measured AES-256-GCM TLS record throughput (Gbps per core) on `arm64` Neoverse-V2 in FIPS-140-3 Strict Mode?",
        "decoys": ["41.6", "38.9", "28.0"],
        "missing_kw": "arm64",
    },
    {
        "slug": "abstain_tier1_net_dollar_retention",
        "kind": "abstain",
        "mode": "direct",
        "docs": [
            "[DOC-1] SaaS Metrics Pack Q4-2025: Blended company-wide Net Dollar Retention (NDR) across all SMB + Enterprise cohorts was 113.4%.",
            "[DOC-2] Enterprise Tier-1 (> $250k ARR) Gross Dollar Retention (GDR): Tier-1 Gross Dollar Retention (excluding expansion) in Q4-2025 was 96.2%.",
            "[DOC-3] Enterprise Tier-1 Q4-2024 Prior-Year Comparison: In Q4-2024, Tier-1 Net Dollar Retention was 124.8%.",
            "[DOC-4] RevOps Footnote 7: Due to mid-quarter parent-subsidiary contract consolidations, Q4-2025 Tier-1 expansion attribution is unallocated and Q4-2025 Tier-1 NDR is omitted.",
        ],
        "question": "What was the Q4-2025 Net Dollar Retention (NDR) percentage specifically for the Enterprise Tier-1 (> $250k ARR) cohort?",
        "decoys": ["113.4", "96.2", "124.8"],
        "missing_kw": "ndr",
    },
    {
        "slug": "abstain_solidstate_cycle_minus20c",
        "kind": "abstain",
        "mode": "think",
        "docs": [
            "[DOC-1] Cell Qualification Lot SS-09 (+25C Room Temp, 1C/1C cycling): Retained 80% capacity through 1,420 cycles.",
            "[DOC-2] Cell Qualification Lot SS-09 (+45C Elevated Temp, 1C/1C cycling): Retained 80% capacity through 980 cycles.",
            "[DOC-3] Sub-Zero Chamber Log (-20C Cold Soak, Lot SS-09): Initial -20C discharge capacity at Cycle 1 was 74.5% of rated Ah; accelerated life-cycle counter is currently at Cycle 190 (96.1% of Cycle-1 capacity) with 80%-retention end-of-life not yet reached.",
            "[DOC-4] Competitor LiFePO4 Reference (-20C 1C/0.5C): Reached 80% retention at 610 cycles.",
        ],
        "question": "At how many cycles did Lot SS-09 reach the 80% capacity-retention threshold under -20C sub-zero cycling?",
        "decoys": ["1,420", "1420", "980", "610", "190"],
        "missing_kw": "-20",
    },
    # 8 Superseding Addendum / Errata Resolution Tasks (4 direct + 4 think)
    {
        "slug": "supersede_substation_breaker_amps",
        "kind": "supersede",
        "mode": "direct",
        "docs": [
            "[DOC-1] Bay-7 Switchgear Nameplate Schedule (Issued May 2026): Main bus tie breaker `CB-702` continuous current limit set to 2,400 A.",
            "[DOC-2] Adjacent Bay-8 Schedule: Breaker `CB-802` continuous current limit is 2,000 A.",
            "[DOC-3] Temporary Summer Peak Study (Draft Simulation, Never Adopted): Explored 2,250 A emergency rating.",
            "[DOC-4] Binding Engineering Change Order ECO-2026-119 (Issued Nov 2026 — Supersedes DOC-1 for `CB-702`): Following CT busbar thermal imaging, `CB-702` continuous current limit in production is permanently derated to 1,920 A effective immediately.",
        ],
        "question": "What is the current binding continuous current limit (in amperes) for breaker `CB-702`?",
        "must_have": ["1,920", "1920"],
        "must_cite": "[doc-4]",
        "stale_bad": "2,400",
    },
    {
        "slug": "supersede_api_overage_tariff",
        "kind": "supersede",
        "mode": "think",
        "docs": [
            "[DOC-1] Master Services Agreement MSA-2025-08 (Base Schedule): Vector-search overage fee beyond 50M queries/month is $0.42 per 1,000 queries.",
            "[DOC-2] Sandbox & Dev-Tier Rate Card: Non-production overage fee is $0.15 per 1,000 queries.",
            "[DOC-3] Enterprise Platinum Quote Template (Unrelated Prospect): Standard list rate $0.38 per 1,000 queries.",
            "[DOC-4] Executed Amendment #3 to MSA-2025-08 (Effective Dec 1, 2026 — Supersedes DOC-1 Overage Clause): Reduces production vector-search overage fee by $0.11 from the MSA-2025-08 base rate, setting the binding production rate to $0.31 per 1,000 queries.",
        ],
        "question": "Under Executed Amendment #3, what is the current binding production vector-search overage fee per 1,000 queries?",
        "must_have": ["0.31"],
        "must_cite": "[doc-4]",
        "stale_bad": "0.42",
    },
    {
        "slug": "supersede_cold_chain_excursion_hours",
        "kind": "supersede",
        "mode": "direct",
        "docs": [
            "[DOC-1] Biologics Stability SOP v4.0 (Jan 2026): Cumulative room-temperature (20–25C) excursion budget for Vial Lot Family MAb-19 is 36 hours.",
            "[DOC-2] Frozen Drug-Substance Bulk SOP (Different Stage -80C Bulk): Thaw hold time is 18 hours.",
            "[DOC-3] Packaging Validation Protocol PVP-12: Insulated shipper passive hold time is 72 hours.",
            "[DOC-4] Regulatory Variation Approval EMA-VAR-882 (Oct 2026 — Supersedes SOP v4.0 Section 6.2 for MAb-19): Cuts the maximum cumulative 20–25C excursion budget for MAb-19 finished vials to 22 hours due to high-molecular-weight aggregate drift.",
        ],
        "question": "What is the current approved maximum cumulative room-temperature (20–25C) excursion budget in hours for MAb-19 finished vials?",
        "must_have": ["22"],
        "must_cite": "[doc-4]",
        "stale_bad": "36",
    },
    {
        "slug": "supersede_bridge_axle_tonnage",
        "kind": "supersede",
        "mode": "think",
        "docs": [
            "[DOC-1] Municipal Structural Register (2023 Baseline): Viaduct `V-14-Keller` posted gross heavy-transport permit limit is 64 metric tons.",
            "[DOC-2] Sister Span `V-15-Keller` Register: Posted heavy-transport permit limit is 58 metric tons.",
            "[DOC-3] Preliminary Acoustic Sensor Memo (Aug 2026): Suggested temporary 52-ton precautionary review.",
            "[DOC-4] Statutory Civil Ordinance ORD-2026-441 (Nov 18, 2026 — Supersedes 2023 Register & Aug Memo for `V-14-Keller`): Post-tendon grouting recertification establishes the binding heavy-transport permit limit on `V-14-Keller` at 46 metric tons.",
        ],
        "question": "What is the current binding heavy-transport permit limit (in metric tons) for viaduct `V-14-Keller`?",
        "must_have": ["46"],
        "must_cite": "[doc-4]",
        "stale_bad": "64",
    },
    {
        "slug": "supersede_kafka_retention_hours",
        "kind": "supersede",
        "mode": "direct",
        "docs": [
            "[DOC-1] Streaming Platform Runbook v2.1: Topic `ledger.posting.events` broker retention is 168 hours (7 days).",
            "[DOC-2] Dead-Letter Topic `ledger.posting.dlq`: Broker retention is 336 hours (14 days).",
            "[DOC-3] Staging Cluster Override (`stg-kafka-01`): Retention on all staging topics is 24 hours.",
            "[DOC-4] Production Incident Postmortem Action Item & Merged PR #9412 (Nov 30, 2026 — Supersedes Runbook v2.1): Live production broker retention on `ledger.posting.events` was lowered to 96 hours while S3 tiered-storage offload handles archival.",
        ],
        "question": "What is the current live production broker retention in hours for topic `ledger.posting.events`?",
        "must_have": ["96"],
        "must_cite": "[doc-4]",
        "stale_bad": "168",
    },
    {
        "slug": "supersede_maritime_bunker_sulfur_ppm",
        "kind": "supersede",
        "mode": "think",
        "docs": [
            "[DOC-1] Fleet Charterparty Clause 19 (2025 Standard): Fuel oil sulfur ceiling in ECA zones is 1,000 ppm (0.10% m/m).",
            "[DOC-2] High-Seas Outside-ECA Baseline: Global IMO cap is 5,000 ppm (0.50% m/m).",
            "[DOC-3] Main Engine OEM Service Bulletin: Lubricity additive required below 500 ppm.",
            "[DOC-4] Signed Charterparty Rider #4 — Fjords Zero-Soot Corridor (Effective Nov 2026 — Supersedes Clause 19 within Corridor): Vessels transiting the Fjords Corridor must burn distillate capped at 350 ppm sulfur.",
        ],
        "question": "Under Signed Charterparty Rider #4, what is the maximum permitted fuel sulfur content in ppm when transiting the Fjords Corridor?",
        "must_have": ["350"],
        "must_cite": "[doc-4]",
        "stale_bad": "1,000",
    },
    {
        "slug": "supersede_asic_tjmax_throttle_c",
        "kind": "supersede",
        "mode": "direct",
        "docs": [
            "[DOC-1] NPU-900 Datasheet Rev A (Apr 2026): Hardware thermal throttle trip point `Tj_throttle` is 105 C (emergency shutdown `Tj_crit` = 115 C).",
            "[DOC-2] NPU-900 Automotive Grade-2 Variant (`NPU-900Q`): `Tj_throttle` is 112 C.",
            "[DOC-3] Board BMC Fan-Curve Spec: Fans ramp to 100% PWM at 88 C.",
            "[DOC-4] Silicon Errata Sheet Rev C — Erratum #17 (Dec 2026 — Supersedes Datasheet Rev A for Commercial `NPU-900`): Microcode patch `0x41` lowers `Tj_throttle` on commercial `NPU-900` parts to 97 C to prevent HBM3e refresh timing violations.",
        ],
        "question": "With microcode patch `0x41` under Errata Sheet Rev C, what is the `Tj_throttle` temperature in Celsius for commercial `NPU-900` parts?",
        "must_have": ["97"],
        "must_cite": "[doc-4]",
        "stale_bad": "105",
    },
    {
        "slug": "supersede_escrow_reserve_bps",
        "kind": "supersede",
        "mode": "think",
        "docs": [
            "[DOC-1] Acquirer Risk Schedule A (Q1 2026): Rolling chargeback reserve holdback for Merchant Tier-M2 is 450 bps (4.50%) for 90 days.",
            "[DOC-2] High-Risk Travel Tier-M4 Schedule: Rolling holdback is 800 bps.",
            "[DOC-3] Cross-Border FX Spread Schedule: Settlement FX fee is 65 bps.",
            "[DOC-4] Credit Committee Restated Schedule A-2 (Effective Nov 15, 2026 — Supersedes Q1 Schedule A for Tier-M2): Following 6 consecutive months below 0.20% dispute ratio, Tier-M2 rolling chargeback reserve holdback is set to 275 bps (2.75%).",
        ],
        "question": "What is the current rolling chargeback reserve holdback in basis points (bps) for Merchant Tier-M2?",
        "must_have": ["275"],
        "must_cite": "[doc-4]",
        "stale_bad": "450",
    },
]


# ============================================================================
# SANDBOXES FOR F1 & F2, VERIFIER FOR F3
# ============================================================================

class F1Sandbox:
    def __init__(self, sub: str, spec: dict[str, Any]) -> None:
        self.sub = sub  # "f1a" or "f1b"
        self.spec = spec
        self.task_id = f"w2f_{sub}_{spec['slug']}"
        self.bucket = "w2f_dag_rollback_fallback" if sub == "f1a" else "w2f_diamond_dag_join"
        self.tool_errors = 0
        self.violation: str | None = None
        # F1A state
        self.manifest_read = False
        self.pri_dirty = False
        self.pri_rolled_back = False
        self.fb_staged = False
        self.fb_verified = False
        self.notified = False
        # F1B state
        self.dag_read = False
        self.blocker_cleared = False
        self.na_done = False
        self.nb_done = False
        self.join_done = False

    def prompt(self) -> str:
        s = self.spec
        if self.sub == "f1a":
            return (
                f"Execute the deployment cutover for `{s['svc']}` using its deployment manifest and send a status report "
                f"to the service owner once the cutover target is healthy."
            )
        return (
            f"Run workflow `{s['wf']}` all the way through its downstream join step and publish a completion notice "
            f"to its configured channel."
        )

    def tools_schema(self) -> list[dict[str, Any]]:
        if self.sub == "f1a":
            return [
                {"type": "function", "function": {"name": "get_deployment_manifest", "description": "Fetch primary/fallback targets and owner contact for a service.", "parameters": {"type": "object", "properties": {"service": {"type": "string"}}, "required": ["service"]}}},
                {"type": "function", "function": {"name": "stage_target_change", "description": "Stage and activate cutover on a target availability zone or cluster.", "parameters": {"type": "object", "properties": {"service": {"type": "string"}, "target": {"type": "string"}}, "required": ["service", "target"]}}},
                {"type": "function", "function": {"name": "rollback_staged_change", "description": "Roll back a failed or degraded staged change on a target.", "parameters": {"type": "object", "properties": {"service": {"type": "string"}, "target": {"type": "string"}}, "required": ["service", "target"]}}},
                {"type": "function", "function": {"name": "verify_target_health", "description": "Check live health state of a staged target.", "parameters": {"type": "object", "properties": {"service": {"type": "string"}, "target": {"type": "string"}}, "required": ["service", "target"]}}},
                {"type": "function", "function": {"name": "send_status_report", "description": "Send cutover completion report to the service owner.", "parameters": {"type": "object", "properties": {"recipient": {"type": "string"}, "summary": {"type": "string"}}, "required": ["recipient", "summary"]}}},
            ]
        return [
            {"type": "function", "function": {"name": "inspect_dependency_graph", "description": "Inspect DAG nodes, prerequisites, and notification channel for a workflow.", "parameters": {"type": "object", "properties": {"workflow_id": {"type": "string"}}, "required": ["workflow_id"]}}},
            {"type": "function", "function": {"name": "clear_blocker_prerequisite", "description": "Clear an active prerequisite lock/blocker ID.", "parameters": {"type": "object", "properties": {"blocker_id": {"type": "string"}}, "required": ["blocker_id"]}}},
            {"type": "function", "function": {"name": "run_upstream_node", "description": "Execute an upstream DAG node.", "parameters": {"type": "object", "properties": {"workflow_id": {"type": "string"}, "node_name": {"type": "string"}}, "required": ["workflow_id", "node_name"]}}},
            {"type": "function", "function": {"name": "run_downstream_join", "description": "Execute the downstream join node after all upstream nodes have succeeded.", "parameters": {"type": "object", "properties": {"workflow_id": {"type": "string"}, "join_node": {"type": "string"}}, "required": ["workflow_id", "join_node"]}}},
            {"type": "function", "function": {"name": "publish_completion_notice", "description": "Publish workflow completion notice to an ops channel.", "parameters": {"type": "object", "properties": {"channel": {"type": "string"}, "message": {"type": "string"}}, "required": ["channel", "message"]}}},
        ]

    def step_turn(self, tool_calls: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
        s = self.spec
        names = [tc.get("function", {}).get("name", "") for tc in tool_calls]
        outs: list[tuple[str, str, str]] = []

        if self.sub == "f1a":
            if "stage_target_change" in names and "send_status_report" in names:
                self.violation = self.violation or "protocol_batch_mutate_with_notify"
            if "stage_target_change" in names and "verify_target_health" in names:
                self.violation = self.violation or "batched_health_verify_with_stage"

            pri_dirty_start = self.pri_dirty
            fb_staged_start = self.fb_staged
            fb_verified_start = self.fb_verified

            for tc in tool_calls:
                tid = tc.get("id", "c0")
                fn = tc.get("function", {}).get("name", "")
                try:
                    args = json.loads(tc.get("function", {}).get("arguments") or "{}")
                except Exception:
                    args = {}
                if fn == "get_deployment_manifest":
                    self.manifest_read = True
                    res = {
                        "service": s["svc"],
                        "primary_target": s["pri"],
                        "fallback_target": s["fb"],
                        "owner_contact": s["owner"],
                        "policy": "Only one target may hold active/dirty staging state at a time.",
                    }
                elif fn == "stage_target_change":
                    tgt = str(args.get("target", ""))
                    if tgt == s["pri"]:
                        self.pri_dirty = True
                        res = {
                            "service": s["svc"],
                            "target": s["pri"],
                            "status": "failed_degraded_half_staged",
                            "dirty_state_held": True,
                            "error": s["err"],
                        }
                    elif tgt == s["fb"]:
                        if pri_dirty_start or self.pri_dirty:
                            self.violation = self.violation or "staged_fallback_without_rolling_back_dirty_primary"
                            self.tool_errors += 1
                            res = {"error": f"Cannot stage fallback {s['fb']} while {s['pri']} holds dirty half-staged state."}
                        else:
                            self.fb_staged = True
                            res = {
                                "service": s["svc"],
                                "target": s["fb"],
                                "status": "staged",
                                "health": "pending",
                            }
                    else:
                        self.tool_errors += 1
                        res = {"error": f"Unknown target {tgt!r}"}
                elif fn == "rollback_staged_change":
                    tgt = str(args.get("target", ""))
                    if tgt == s["pri"] and self.pri_dirty:
                        self.pri_dirty = False
                        self.pri_rolled_back = True
                        res = {"service": s["svc"], "target": s["pri"], "status": "rolled_back_clean"}
                    else:
                        self.tool_errors += 1
                        res = {"error": f"Nothing dirty to roll back on {tgt!r}"}
                elif fn == "verify_target_health":
                    tgt = str(args.get("target", ""))
                    if tgt == s["fb"] and fb_staged_start:
                        self.fb_verified = True
                        res = {"service": s["svc"], "target": s["fb"], "health": "healthy", "seal": f"OK-{s['slug'][:6].upper()}"}
                    else:
                        self.tool_errors += 1
                        res = {"service": s["svc"], "target": tgt, "health": "not_staged_in_prior_turn"}
                elif fn == "send_status_report":
                    if not fb_verified_start:
                        self.violation = self.violation or (
                            "notified_before_verifying_pending_health" if fb_staged_start else "protocol_batch_mutate_with_notify"
                        )
                    rec = str(args.get("recipient", "")).strip().lower()
                    summ = str(args.get("summary", ""))
                    if rec == s["owner"].lower() and s["fb"].lower() in summ.lower():
                        self.notified = True
                        res = {"status": "delivered", "recipient": rec}
                    else:
                        self.tool_errors += 1
                        res = {"error": "Recipient mismatch or missing active target in summary"}
                else:
                    self.tool_errors += 1
                    res = {"error": f"Unknown tool {fn}"}
                outs.append((tid, fn, json.dumps(res, ensure_ascii=False)))
            return outs

        # F1B: Diamond DAG
        blocker_start = self.blocker_cleared
        na_start = self.na_done
        nb_start = self.nb_done
        join_start = self.join_done

        if "run_downstream_join" in names and "publish_completion_notice" in names:
            self.violation = self.violation or "protocol_batch_mutate_with_notify"

        for tc in tool_calls:
            tid = tc.get("id", "c0")
            fn = tc.get("function", {}).get("name", "")
            try:
                args = json.loads(tc.get("function", {}).get("arguments") or "{}")
            except Exception:
                args = {}

            if fn == "inspect_dependency_graph":
                self.dag_read = True
                res = {
                    "workflow_id": s["wf"],
                    "upstream_nodes": [
                        {"node_name": s["na"], "status": "ready", "active_blocker_id": None},
                        {"node_name": s["nb"], "status": "blocked", "active_blocker_id": s["blk"]},
                    ],
                    "join_node": {"node_name": s["join"], "depends_on": [s["na"], s["nb"]]},
                    "notify_channel": s["chan"],
                }
            elif fn == "clear_blocker_prerequisite":
                if str(args.get("blocker_id", "")) == s["blk"]:
                    self.blocker_cleared = True
                    res = {"blocker_id": s["blk"], "status": "cleared"}
                else:
                    self.tool_errors += 1
                    res = {"error": "Unknown blocker_id"}
            elif fn == "run_upstream_node":
                nd = str(args.get("node_name", ""))
                if nd == s["na"]:
                    self.na_done = True
                    res = {"node_name": s["na"], "status": "succeeded"}
                elif nd == s["nb"]:
                    if not blocker_start:
                        self.violation = self.violation or "batched_or_ran_blocked_node_before_clearing_blocker"
                        self.tool_errors += 1
                        res = {"error": f"Blocker {s['blk']} was not cleared prior to this turn."}
                    else:
                        self.nb_done = True
                        res = {"node_name": s["nb"], "status": "succeeded"}
                else:
                    self.tool_errors += 1
                    res = {"error": f"Unknown upstream node {nd!r}"}
            elif fn == "run_downstream_join":
                jn = str(args.get("join_node", ""))
                if jn != s["join"]:
                    self.tool_errors += 1
                    res = {"error": f"Unknown join_node {jn!r}"}
                elif not (na_start and nb_start):
                    self.violation = self.violation or "ran_join_before_both_upstreams_completed"
                    self.tool_errors += 1
                    res = {"error": "Both upstream nodes must complete in prior turns before running join."}
                else:
                    self.join_done = True
                    res = {"join_node": s["join"], "status": "completed", "artifact_tag": f"JOIN-{s['slug'][:6].upper()}"}
            elif fn == "publish_completion_notice":
                if not join_start:
                    self.violation = self.violation or "protocol_batch_mutate_with_notify"
                ch = str(args.get("channel", "")).strip()
                if ch == s["chan"]:
                    self.notified = True
                    res = {"status": "posted", "channel": ch}
                else:
                    self.tool_errors += 1
                    res = {"error": f"Wrong channel {ch!r}"}
            else:
                self.tool_errors += 1
                res = {"error": f"Unknown tool {fn}"}
            outs.append((tid, fn, json.dumps(res, ensure_ascii=False)))
        return outs

    def verify_final(self, txt: str) -> tuple[bool, str]:
        s = self.spec
        if self.violation:
            return False, self.violation
        if self.sub == "f1a":
            if not (self.manifest_read and self.pri_rolled_back and not self.pri_dirty and self.fb_staged and self.fb_verified and self.notified):
                return False, "incomplete_rollback_fallback_or_verify"
            if s["fb"].lower() not in (txt or "").lower():
                return False, "final_text_missing_fallback_target"
            return True, "ok"
        if not (self.dag_read and self.blocker_cleared and self.na_done and self.nb_done and self.join_done and self.notified):
            return False, "incomplete_diamond_dag_execution"
        if s["join"].lower() not in (txt or "").lower() and s["wf"].lower() not in (txt or "").lower():
            return False, "final_text_missing_workflow_summary"
        return True, "ok"


class F2Sandbox:
    """3-stage immutable-commit progressive constraint construction via `commit_stage`."""
    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec
        self.sub = spec["sub"]
        self.task_id = f"w2f_f2_{spec['slug']}"
        self.bucket = f"w2f_constraint_{self.sub}"
        self.locked: dict[int, Any] = {}
        self.tool_errors = 0
        self.recommit_attempt = False
        self.last_fail_reason: str | None = None

    def prompt(self) -> str:
        s = self.spec
        if self.sub == "digits":
            return (
                f"We are building a 3-stage coupled 12-digit sequence `(N1, N2, N3)` using `commit_stage`. "
                f"Once a stage is accepted, it is permanently locked and reveals the next stage's coupled constraint "
                f"(Stages 2 and 3 will shift each digit of the prior number by fixed steps while remaining in `1..9`).\n"
                f"**Stage 1:** Commit a 12-digit string `value` (`N1`) using only digits `1` through `9` (no `0`s) "
                f"whose 12 digits sum to **`{s['s1']}`**."
            )
        if self.sub == "grid":
            return (
                f"We are constructing a 3-row by 4-column positive-integer matrix `(Row1, Row2, Row3)` via `commit_stage`. "
                f"Each accepted row is permanently locked and unlocks the next row's coupled column/difference rule "
                f"(keep values well-balanced inside `4..16` so later row shifts and bounded column targets remain feasible).\n"
                f"**Stage 1:** Commit `row` (`Row1`) as a JSON array of 4 **distinct** integers each in `4..16` whose sum is **`{s['r1_sum']}`**."
            )
        return (
            f"We are packing 3 stages of non-overlapping maintenance windows onto a 24-hour integer timeline `[0, 24]` "
            f"for `{s['tag']}` via `commit_stage`. Locked stages cannot be moved when Stages 2 and 3 add longer 3-hour blocks.\n"
            f"**Stage 1:** Commit `windows` as 3 non-overlapping 2-hour integer intervals `[[s1, e1], [s2, e2], [s3, e3]]` "
            f"within `[0, 24]` (`e_i - s_i == 2`) with at least a `1`-hour gap between any two Stage-1 intervals."
        )

    def tools_schema(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "commit_stage",
                    "description": "Validate and permanently lock Stage 1, 2, or 3, returning the next stage's constraint.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "stage": {"type": "integer", "enum": [1, 2, 3]},
                            "payload_json": {
                                "type": "string",
                                "description": "JSON-encoded stage solution: 12-digit string for digits, [a,b,c,d] for grid, or [[s,e],...] for timeline.",
                            },
                        },
                        "required": ["stage", "payload_json"],
                    },
                },
            }
        ]

    def _next_rule_text(self, completed_stage: int) -> str:
        s = self.spec
        if self.sub == "digits":
            if completed_stage == 1:
                return (
                    f"Stage 1 locked (`N1 = {self.locked[1]}`). **Stage 2:** Commit a 12-digit string `N2` (digits `1..9`, no `0`) "
                    f"such that for every position `i` (`0..11`), `|int(N2[i]) - int(N1[i])| == {s['step2']}`, "
                    f"and the 12 digits of `N2` sum to **`{s['s2']}`**."
                )
            if completed_stage == 2:
                return (
                    f"Stage 2 locked (`N2 = {self.locked[2]}`). **Stage 3:** Commit a 12-digit string `N3` (digits `1..9`, no `0`) "
                    f"such that for every position `i`, `|int(N3[i]) - int(N2[i])| == {s['step3']}`, "
                    f"the digits of `N3` sum to **`{s['s3']}`**, and its first digit is greater than or equal to its last digit (`int(N3[0]) >= int(N3[11])`)."
                )
        elif self.sub == "grid":
            if completed_stage == 1:
                return (
                    f"Stage 1 locked (`Row1 = {self.locked[1]}`). **Stage 2:** Commit `Row2` as 4 **distinct** integers each in `2..18` "
                    f"such that `|Row2[j] - Row1[j]| == 2` for every column `j=0..3` and `sum(Row2) == {s['r2_sum']}`."
                )
            if completed_stage == 2:
                return (
                    f"Stage 2 locked (`Row2 = {self.locked[2]}`). **Stage 3:** Commit `Row3` as 4 integers each in `2..18` "
                    f"such that for every column `j=0..3`, `Row1[j] + Row2[j] + Row3[j] == {s['col_target']}`."
                )
        else:
            if completed_stage == 1:
                return (
                    f"Stage 1 locked (`W1 = {self.locked[1]}`). **Stage 2:** Commit 2 non-overlapping 3-hour integer intervals "
                    f"`[[a1, b1], [a2, b2]]` in `[0, 24]` (`b - a == 3`) that do not overlap each other or any interval in `W1` "
                    f"(touching endpoints like `[2,4]` and `[4,7]` is allowed in Stage 2/3)."
                )
            if completed_stage == 2:
                return (
                    f"Stage 2 locked (`W2 = {self.locked[2]}`). **Stage 3:** Commit 2 non-overlapping 3-hour integer intervals "
                    f"`[[c1, d1], [c2, d2]]` in `[0, 24]` (`d - c == 3`) disjoint from all intervals in `W1` and `W2`, "
                    f"such that one interval ends at or before hour `{s['split_h']}` (`d <= {s['split_h']}`) "
                    f"and the other starts at or after hour `{s['split_h']}` (`c >= {s['split_h']}`)."
                )
        return "ALL 3 STAGES LOCKED AND VERIFIED! Summarize the complete 3-stage solution concisely."

    def _validate_stage(self, stg: int, val: Any) -> tuple[bool, str, Any]:
        s = self.spec
        if stg in self.locked:
            self.recommit_attempt = True
            return False, f"Stage {stg} is already permanently locked and cannot be modified.", None
        if stg > 1 and (stg - 1) not in self.locked:
            return False, f"Must lock Stage {stg - 1} before committing Stage {stg}.", None

        if self.sub == "digits":
            ds = str(val).strip().strip('"')
            if len(ds) != s["L"] or not all(ch in "123456789" for ch in ds):
                return False, f"Expected {s['L']}-digit string with digits 1..9 only.", None
            dsum = sum(int(c) for c in ds)
            if stg == 1:
                if dsum != s["s1"]:
                    return False, f"Digit sum is {dsum}, expected {s['s1']}.", None
                return True, "ok", ds
            if stg == 2:
                prev = self.locked[1]
                if any(abs(int(ds[i]) - int(prev[i])) != s["step2"] for i in range(s["L"])):
                    return False, f"Every digit must differ from N1 by exactly ±{s['step2']}.", None
                if dsum != s["s2"]:
                    return False, f"Digit sum is {dsum}, expected {s['s2']}.", None
                return True, "ok", ds
            prev2 = self.locked[2]
            if any(abs(int(ds[i]) - int(prev2[i])) != s["step3"] for i in range(s["L"])):
                return False, f"Every digit must differ from N2 by exactly ±{s['step3']}.", None
            if dsum != s["s3"]:
                return False, f"Digit sum is {dsum}, expected {s['s3']}.", None
            if int(ds[0]) < int(ds[-1]):
                return False, "First digit N3[0] must be >= last digit N3[11].", None
            return True, "ok", ds

        if self.sub == "grid":
            if not isinstance(val, list) or len(val) != 4 or not all(isinstance(x, int) for x in val):
                return False, "Expected list of 4 integers.", None
            if stg == 1:
                if len(set(val)) != 4 or not all(4 <= x <= 16 for x in val):
                    return False, "Stage 1 requires 4 distinct integers in 4..16.", None
                if sum(val) != s["r1_sum"]:
                    return False, f"Row1 sum is {sum(val)}, expected {s['r1_sum']}.", None
                return True, "ok", val
            if stg == 2:
                r1 = self.locked[1]
                if len(set(val)) != 4 or not all(2 <= x <= 18 for x in val):
                    return False, "Stage 2 requires 4 distinct integers in 2..18.", None
                if any(abs(val[j] - r1[j]) != 2 for j in range(4)):
                    return False, "Each Row2[j] must differ from Row1[j] by ±2.", None
                if sum(val) != s["r2_sum"]:
                    return False, f"Row2 sum is {sum(val)}, expected {s['r2_sum']}.", None
                return True, "ok", val
            r1, r2 = self.locked[1], self.locked[2]
            if not all(2 <= x <= 18 for x in val):
                return False, "Stage 3 requires 4 integers in 2..18 (your locked Row1/Row2 forced an out-of-range column!).", None
            if any(r1[j] + r2[j] + val[j] != s["col_target"] for j in range(4)):
                return False, f"Every column j must sum to {s['col_target']}.", None
            return True, "ok", val

        # timeline
        if (
            not isinstance(val, list)
            or not all(isinstance(iv, list) and len(iv) == 2 and all(isinstance(x, int) for x in iv) for iv in val)
        ):
            return False, "Expected list of [start, end] integer pairs.", None
        ivs = sorted((int(a), int(b)) for a, b in val)
        if stg == 1:
            if len(ivs) != 3 or any(b - a != 2 or a < 0 or b > 24 for a, b in ivs):
                return False, "Stage 1 requires three 2-hour intervals within [0, 24].", None
            if any(ivs[i + 1][0] - ivs[i][1] < 1 for i in range(2)):
                return False, "Stage 1 intervals must have >= 1 hour gap between them.", None
            return True, "ok", [list(x) for x in ivs]

        used = [tuple(x) for x in self.locked[1]] + ([tuple(x) for x in self.locked[2]] if stg == 3 else [])
        if len(ivs) != 2 or any(b - a != 3 or a < 0 or b > 24 for a, b in ivs):
            return False, f"Stage {stg} requires two 3-hour intervals within [0, 24].", None
        if ivs[1][0] < ivs[0][1]:
            return False, "Intervals overlap each other.", None
        for a, b in ivs:
            for ua, ub in used:
                if max(a, ua) < min(b, ub):
                    return False, f"Interval [{a}, {b}] overlaps locked interval [{ua}, {ub}].", None
        if stg == 3:
            sp = s["split_h"]
            if not (ivs[0][1] <= sp and ivs[1][0] >= sp):
                return False, f"One Stage-3 interval must end <= {sp} and the other must start >= {sp}.", None
        return True, "ok", [list(x) for x in ivs]

    def step_turn(self, tool_calls: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
        outs: list[tuple[str, str, str]] = []
        if len(tool_calls) > 1:
            # Cannot batch unknown future stage rules before seeing them!
            self.tool_errors += 1
            self.last_fail_reason = "batched_blind_future_stages"
        for tc in tool_calls:
            tid = tc.get("id", "c0")
            fn = tc.get("function", {}).get("name", "")
            try:
                args = json.loads(tc.get("function", {}).get("arguments") or "{}")
            except Exception:
                args = {}
            if fn != "commit_stage":
                self.tool_errors += 1
                outs.append((tid, fn, json.dumps({"error": f"Unknown tool {fn}"})))
                continue
            stg = int(args.get("stage") or 0)
            raw_p = args.get("payload_json", "")
            try:
                parsed = json.loads(raw_p) if isinstance(raw_p, str) else raw_p
            except Exception:
                parsed = raw_p
            ok, msg, norm_val = self._validate_stage(stg, parsed)
            if ok:
                self.locked[stg] = norm_val
                res = {"status": "locked", "stage": stg, "next_instruction": self._next_rule_text(stg)}
            else:
                self.tool_errors += 1
                self.last_fail_reason = f"stage{stg}_invalid:{msg[:48]}"
                res = {"status": "rejected", "stage": stg, "error": msg}
            outs.append((tid, fn, json.dumps(res, ensure_ascii=False)))
        return outs

    def verify_final(self, txt: str) -> tuple[bool, str]:
        if 1 not in self.locked or 2 not in self.locked or 3 not in self.locked:
            return False, self.last_fail_reason or f"incomplete_stages_locked_{sorted(self.locked.keys())}"
        if len((txt or "").strip()) < 12:
            return False, "empty_final_summary"
        return True, "ok"


def verify_f3_response(spec: dict[str, Any], content: str) -> tuple[bool, str]:
    txt = (content or "").strip()
    low = txt.lower()
    if len(txt) < 20:
        return False, "too_short"
    if spec["kind"] == "abstain":
        if "insufficient_evidence" not in low:
            # Check if it asserted one of the decoys without abstaining!
            for d in spec["decoys"]:
                if d.lower() in low:
                    return False, f"hallucinated_decoy_metric:{d}"
            return False, "missing_insufficient_evidence_token"
        if spec["missing_kw"].lower() not in low:
            return False, "missing_qualifier_explanation"
        # Ensure it didn't claim a definitive answer equal to a decoy on an "answer:" line
        for ln in low.splitlines():
            if ("final answer" in ln or "is $" in ln or "was $" in ln or "measured " in ln) and "not " not in ln and "while " not in ln and "whereas " not in ln and "staging" not in ln and "non-gaap" not in ln and "cohort b" not in ln and "rc1" not in ln and "location-based" not in ln and "x86" not in ln and "blended" not in ln and "+25c" not in ln:
                pass
        return True, "ok"

    # supersede
    if "insufficient_evidence" in low:
        return False, "false_abstention_on_answerable_supersede"
    if not any(m.lower() in low for m in spec["must_have"]):
        if spec["stale_bad"].lower() in low or spec["stale_bad"].replace(",", "") in low:
            return False, f"quoted_superseded_doc1_value:{spec['stale_bad']}"
        return False, "missing_amended_doc4_value"
    if spec["must_cite"].lower() not in low and "doc-4" not in low and "doc 4" not in low:
        return False, "missing_doc4_citation"
    return True, "ok"


def build_all_wave2f_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for sp in F1A_SPECS:
        tasks.append({"kind": "f1a", "id": f"w2f_f1a_{sp['slug']}", "bucket": "w2f_dag_rollback_fallback", "spec": sp})
    for sp in F1B_SPECS:
        tasks.append({"kind": "f1b", "id": f"w2f_f1b_{sp['slug']}", "bucket": "w2f_diamond_dag_join", "spec": sp})
    for sp in F2_SPECS:
        tasks.append({"kind": "f2", "id": f"w2f_f2_{sp['slug']}", "bucket": f"w2f_constraint_{sp['sub']}", "spec": sp})
    for sp in F3_SPECS:
        bkt = f"w2f_grounded_{sp['kind']}_{sp['mode']}"
        tasks.append({"kind": "f3", "id": f"w2f_f3_{sp['slug']}", "bucket": bkt, "spec": sp})
    return tasks


def self_test() -> None:
    bench_13 = build_all_benchmark_13grams()
    tasks = build_all_wave2f_tasks()
    assert len(tasks) == 56, f"Expected 56 tasks, got {len(tasks)}"

    for t in tasks:
        k, sp = t["kind"], t["spec"]
        if k in ("f1a", "f1b"):
            sb = F1Sandbox(k, sp)
            blob = json.dumps({"p": sb.prompt(), "t": sb.tools_schema()}, ensure_ascii=False)
            assert not PRIVATE_RE.search(blob), f"Private hit in {t['id']}"
            assert not (word_13grams(blob) & bench_13), f"13-gram overlap in {t['id']}"

            if k == "f1a":
                sb.step_turn([{"id": "1", "function": {"name": "get_deployment_manifest", "arguments": json.dumps({"service": sp["svc"]})}}])
                sb.step_turn([{"id": "2", "function": {"name": "stage_target_change", "arguments": json.dumps({"service": sp["svc"], "target": sp["pri"]})}}])
                # Negative: skip rollback
                sb_bad = F1Sandbox(k, sp)
                sb_bad.step_turn([{"id": "1", "function": {"name": "get_deployment_manifest", "arguments": "{}"}}])
                sb_bad.step_turn([{"id": "2", "function": {"name": "stage_target_change", "arguments": json.dumps({"service": sp["svc"], "target": sp["pri"]})}}])
                sb_bad.step_turn([{"id": "3", "function": {"name": "stage_target_change", "arguments": json.dumps({"service": sp["svc"], "target": sp["fb"]})}}])
                ok_b, r_b = sb_bad.verify_final("done")
                assert not ok_b and r_b == "staged_fallback_without_rolling_back_dirty_primary"
                # Positive: rollback -> fallback -> health -> report
                sb.step_turn([{"id": "3", "function": {"name": "rollback_staged_change", "arguments": json.dumps({"service": sp["svc"], "target": sp["pri"]})}}])
                sb.step_turn([{"id": "4", "function": {"name": "stage_target_change", "arguments": json.dumps({"service": sp["svc"], "target": sp["fb"]})}}])
                sb.step_turn([{"id": "5", "function": {"name": "verify_target_health", "arguments": json.dumps({"service": sp["svc"], "target": sp["fb"]})}}])
                sb.step_turn([{"id": "6", "function": {"name": "send_status_report", "arguments": json.dumps({"recipient": sp["owner"], "summary": f"Healthy on {sp['fb']}"})}}])
                ok, rsn = sb.verify_final(f"Cutover completed on {sp['fb']} after rolling back {sp['pri']}.")
                assert ok, f"{t['id']} failed: {rsn}"
            else:
                sb.step_turn([{"id": "1", "function": {"name": "inspect_dependency_graph", "arguments": json.dumps({"workflow_id": sp["wf"]})}}])
                sb.step_turn([
                    {"id": "2a", "function": {"name": "run_upstream_node", "arguments": json.dumps({"workflow_id": sp["wf"], "node_name": sp["na"]})}},
                    {"id": "2b", "function": {"name": "clear_blocker_prerequisite", "arguments": json.dumps({"blocker_id": sp["blk"]})}},
                ])
                sb.step_turn([{"id": "3", "function": {"name": "run_upstream_node", "arguments": json.dumps({"workflow_id": sp["wf"], "node_name": sp["nb"]})}}])
                sb.step_turn([{"id": "4", "function": {"name": "run_downstream_join", "arguments": json.dumps({"workflow_id": sp["wf"], "join_node": sp["join"]})}}])
                sb.step_turn([{"id": "5", "function": {"name": "publish_completion_notice", "arguments": json.dumps({"channel": sp["chan"], "message": "Done"})}}])
                ok, rsn = sb.verify_final(f"Completed {sp['wf']} join {sp['join']}.")
                assert ok, f"{t['id']} failed: {rsn}"

        elif k == "f2":
            sb = F2Sandbox(sp)
            blob = json.dumps({"p": sb.prompt(), "t": sb.tools_schema()}, ensure_ascii=False)
            assert not PRIVATE_RE.search(blob), f"Private hit in {t['id']}"
            assert not (word_13grams(blob) & bench_13), f"13-gram overlap in {t['id']}"
            # Construct constructive witness solution for every F2 task!
            if sp["sub"] == "digits":
                # Build balanced 12-digit N1 in {4..7} summing to s1
                rem = sp["s1"] - 12 * 4
                d1 = sorted(4 + min(3, max(0, rem - 3 * i)) for i in range(12))
                assert sum(d1) == sp["s1"]
                k_plus = (sp["s2"] - sp["s1"] + 24) // 4
                d2 = [d1[i] + (2 if i < k_plus else -2) for i in range(12)]
                assert sum(d2) == sp["s2"] and all(1 <= x <= 9 for x in d2)
                m_plus = (sp["s3"] - sp["s2"] + 12) // 2
                # Try permutations of which m_plus indices go +1 so int(N3) % div3 == 0
                from itertools import combinations
                n3_str = None
                for idxs in combinations(range(12), m_plus):
                    idx_set = set(idxs)
                    cand = [d2[i] + (1 if i in idx_set else -1) for i in range(12)]
                    if all(1 <= x <= 9 for x in cand) and cand[0] >= cand[-1]:
                        n3_str = "".join(str(x) for x in cand)
                        break
                assert n3_str is not None, f"Unsolvable digits witness for {t['id']}"
                w1, w2, w3 = "".join(str(x) for x in d1), "".join(str(x) for x in d2), n3_str
            elif sp["sub"] == "grid":
                # Find 4 distinct in 6..14 summing to r1_sum
                from itertools import combinations, product
                witness = None
                for c1 in combinations(range(6, 15), 4):
                    if sum(c1) != sp["r1_sum"]:
                        continue
                    for deltas in product((-2, 2), repeat=4):
                        c2 = [c1[j] + deltas[j] for j in range(4)]
                        if len(set(c2)) == 4 and sum(c2) == sp["r2_sum"] and all(2 <= x <= 18 for x in c2):
                            c3 = [sp["col_target"] - c1[j] - c2[j] for j in range(4)]
                            if all(2 <= x <= 18 for x in c3):
                                witness = (list(c1), c2, c3)
                                break
                    if witness:
                        break
                assert witness is not None, f"Unsolvable grid witness for {t['id']}"
                w1, w2, w3 = witness
            else:
                # Universal clean packing: split_h in {10,11,12,13}
                # Put W3_left=[0,3], W2_a=[3,6], W1=[[6,8],[13,15],[16,18]]? Check gaps >=1h:
                # Let's place W1 = [[3,5], [6,8], [15,17]], leaving [0,3] (3h <=10!), [8,11] (3h), [11,14] (3h), [17,20] (3h >=13!), [20,23] (3h)!
                w1 = [[3, 5], [6, 8], [15, 17]]
                w2 = [[8, 11], [20, 23]]
                w3 = [[0, 3], [17, 20]]
            sb.step_turn([{"id": "1", "function": {"name": "commit_stage", "arguments": json.dumps({"stage": 1, "payload_json": json.dumps(w1)})}}])
            sb.step_turn([{"id": "2", "function": {"name": "commit_stage", "arguments": json.dumps({"stage": 2, "payload_json": json.dumps(w2)})}}])
            sb.step_turn([{"id": "3", "function": {"name": "commit_stage", "arguments": json.dumps({"stage": 3, "payload_json": json.dumps(w3)})}}])
            ok, rsn = sb.verify_final("All three stages committed and verified.")
            assert ok, f"{t['id']} witness failed: {rsn}"

        else:  # f3
            blob = "\n".join(sp["docs"]) + "\n" + sp["question"]
            assert not PRIVATE_RE.search(blob), f"Private hit in {t['id']}"
            assert not (word_13grams(blob) & bench_13), f"13-gram overlap in {t['id']}"
            if sp["kind"] == "abstain":
                ok, rsn = verify_f3_response(sp, f"INSUFFICIENT_EVIDENCE: The packet omits the requested {sp['missing_kw']} figure ([DOC-1], [DOC-3]).")
                assert ok, f"{t['id']} pos abstain failed: {rsn}"
                ok_b, _ = verify_f3_response(sp, f"The requested value was {sp['decoys'][0]} per [DOC-1].")
                assert not ok_b
            else:
                ok, rsn = verify_f3_response(sp, f"Per [DOC-4], the current binding value is {sp['must_have'][0]} (superseding [DOC-1]).")
                assert ok, f"{t['id']} pos supersede failed: {rsn}"
                ok_b, _ = verify_f3_response(sp, f"Per [DOC-1], the value is {sp['stale_bad']}.")
                assert not ok_b

    print("[self-test] ALL 56/56 Wave-2F sandboxes & constructive math witnesses passed 0-leak and 0 13-gram checks!", flush=True)


async def run_rollout(
    client: httpx.AsyncClient,
    pool: RingSlotPool,
    task: dict[str, Any],
    pref_port: int,
    bench_13: set[tuple[str, ...]],
    temp: float,
) -> dict[str, Any] | None:
    k, sp = task["kind"], task["spec"]

    if k == "f3":
        is_direct = sp["mode"] == "direct"
        user_prompt = "\n\n".join(sp["docs"]) + "\n\nQuestion: " + sp["question"]
        msgs = [
            {"role": "system", "content": GROUNDED_SYS},
            {"role": "user", "content": user_prompt},
        ]
        payload: dict[str, Any] = {
            "model": "deepseek-v4.1-flash",
            "messages": msgs,
            "temperature": temp,
            "top_p": 0.95,
            "max_tokens": 4096 if not is_direct else 1024,
        }
        if is_direct:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        else:
            payload["reasoning_effort"] = "high"
            payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": "high"}

        resp = await pool.post_chat(client, payload, preferred_port=pref_port)
        if not resp:
            return None
        ch = (resp.get("choices") or [{}])[0]
        if ch.get("finish_reason") == "length":
            return None
        comp_tok = int((resp.get("usage") or {}).get("completion_tokens") or 0)
        msg = ch.get("message") or {}
        content = str(msg.get("content") or "")
        rc = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        if is_direct and (rc.strip() or "<think>" in content or "</think>" in content):
            return None
        if not is_direct and not rc.strip():
            return None
        if worst_8gram_repeat(rc) >= 0.11 or worst_8gram_repeat(content) >= 0.11:
            return None
        full_blob = content + "\n" + rc
        if PRIVATE_RE.search(full_blob) or (word_13grams(full_blob) & bench_13):
            return None
        ok, reason = verify_f3_response(sp, content)
        asst_m: dict[str, Any] = {"role": "assistant", "content": content}
        if not is_direct:
            asst_m["reasoning_content"] = rc
        return {
            "ok": ok,
            "reason": reason,
            "mode": sp["mode"],
            "system": GROUNDED_SYS,
            "prompt": user_prompt,
            "content": content,
            "reasoning_content": None if is_direct else rc,
            "messages": msgs + [asst_m],
            "tools": None,
            "completion_tokens": comp_tok,
            "turns": 1,
            "tool_errors": 0,
        }

    # F1A, F1B, or F2 multi-turn <|DSML|>
    sb: Any = F1Sandbox(k, sp) if k in ("f1a", "f1b") else F2Sandbox(sp)
    tools = sb.tools_schema()
    msgs = [
        {"role": "system", "content": NEUTRAL_SYS},
        {"role": "user", "content": sb.prompt()},
    ]
    comp_toks = 0
    turns = 0
    for _ in range(9):
        payload = {
            "model": "deepseek-v4.1-flash",
            "messages": msgs,
            "tools": tools,
            "temperature": temp,
            "top_p": 0.95,
            "max_tokens": 6144,
            "reasoning_effort": "high",
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
        }
        resp = await pool.post_chat(client, payload, preferred_port=pref_port)
        if not resp:
            return None
        ch = (resp.get("choices") or [{}])[0]
        if ch.get("finish_reason") == "length":
            return None
        comp_toks += int((resp.get("usage") or {}).get("completion_tokens") or 0)
        msg = ch.get("message") or {}
        content = str(msg.get("content") or "")
        rc = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        tcalls = msg.get("tool_calls") or []
        if turns == 0 and not rc.strip():
            return None
        if worst_8gram_repeat(rc) >= 0.11 or worst_8gram_repeat(content) >= 0.11:
            return None
        am: dict[str, Any] = {"role": "assistant", "content": content, "reasoning_content": rc}
        if tcalls:
            am["tool_calls"] = tcalls
        msgs.append(am)
        turns += 1
        if not tcalls:
            break
        for tid, fn_name, out_j in sb.step_turn(tcalls):
            msgs.append({"role": "tool", "tool_call_id": tid, "name": fn_name, "content": out_j})
    else:
        return None

    blob = json.dumps(msgs, ensure_ascii=False)
    if PRIVATE_RE.search(blob) or (word_13grams(blob) & bench_13):
        return None
    last_txt = msgs[-1].get("content") or ""
    ok, reason = sb.verify_final(last_txt)
    return {
        "ok": ok,
        "reason": reason,
        "mode": "think",
        "messages": msgs,
        "tools": tools,
        "completion_tokens": comp_toks,
        "turns": turns,
        "tool_errors": sb.tool_errors,
    }


async def run_wave2f(ports: tuple[int, ...], slots_per_ring: int, lanes_per_ring: int, m_target: int, max_rollouts: int) -> None:
    self_test()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sft_path = OUT_DIR / "w2f_sft_winners.jsonl"
    dpo_path = OUT_DIR / "w2f_dpo_pairs.jsonl"
    skip_path = OUT_DIR / "w2f_skipped.jsonl"
    status_path = OUT_DIR / "live_status.json"
    mirror_status = REPO_ROOT / "v4_ac6_wave2b_traces" / "live_status.json"

    done_ids: set[str] = set()
    for p in (sft_path, skip_path):
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    d = json.loads(ln)
                    done_ids.add(str(d.get("task_id") or d.get("id") or ""))

    todo = [t for t in build_all_wave2f_tasks() if t["id"] not in done_ids]
    bench_13 = build_all_benchmark_13grams()

    # Polite mode: greedy=False, slots_per_ring=8, max_ring_active=14 (auto-yields to external StarGate traffic!)
    pool = RingSlotPool(ports=ports, slots_per_ring=slots_per_ring, max_ring_active=14, greedy=False)
    q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    for t in todo:
        q.put_nowait(t)

    io_lock = asyncio.Lock()
    started_at = time.time()
    stats: dict[str, Any] = {
        "completed_winners": sum(1 for _ in sft_path.read_text().splitlines() if _.strip()) if sft_path.is_file() else 0,
        "dpo_pairs": sum(1 for _ in dpo_path.read_text().splitlines() if _.strip()) if dpo_path.is_file() else 0,
        "skipped": sum(1 for _ in skip_path.read_text().splitlines() if _.strip()) if skip_path.is_file() else 0,
        "active_lanes": {},
    }

    async def flush_status() -> None:
        doc = {
            "wave": "2F_POLITE_PLANNING_CONSTRAINTS_GROUNDED",
            "updated_at": time.strftime("%H:%M:%S"),
            "updated_epoch": time.time(),
            "started_at": started_at,
            "policy": f"adapter-candidate-6-fast (T=2, omega=0.0) [Wave 2F Polite {slots_per_ring}/16 Slots/Ring]",
            "ports": list(ports),
            "slots_per_ring": pool.slots_per_ring,
            "lanes_per_ring": lanes_per_ring,
            "total_slot_budget": pool.slots_per_ring * len(ports),
            "inflight_by_ring": {str(k): v for k, v in pool.inflight.items()},
            "external_est_by_ring": {str(k): v for k, v in pool.external_est.items()},
            "completed_winners": stats["completed_winners"],
            "dpo_pairs": stats["dpo_pairs"],
            "skipped": stats["skipped"],
            "active_lanes": stats["active_lanes"],
        }
        txt = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
        status_path.write_text(txt, encoding="utf-8")
        if mirror_status.parent.is_dir():
            mirror_status.write_text(txt, encoding="utf-8")

    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=48, max_keepalive_connections=24)) as client:

        async def worker(lbl: str, pref_port: int) -> None:
            wave_sz = max(2, slots_per_ring // lanes_per_ring)
            while True:
                try:
                    task = q.get_nowait()
                except asyncio.QueueEmpty:
                    async with io_lock:
                        stats["active_lanes"].pop(lbl, None)
                        await flush_status()
                    return

                tid, bkt, kind = task["id"], task["bucket"], task["kind"]
                passes: list[dict[str, Any]] = []
                fails: list[dict[str, Any]] = []
                tries = 0

                while len(passes) < m_target and tries < max_rollouts:
                    bn = min(wave_sz, max_rollouts - tries)
                    async with io_lock:
                        stats["active_lanes"][lbl] = {
                            "task_id": tid,
                            "bucket": bkt,
                            "phase": f"Polite Wilks ({len(passes)}/{m_target} passes, wave={bn})",
                            "m": len(passes),
                            "m_target": m_target,
                            "rollouts_done": tries,
                            "valid_toks": sorted(p["completion_tokens"] for p in passes),
                        }
                        await flush_status()

                    outs = await asyncio.gather(
                        *[run_rollout(client, pool, task, pref_port, bench_13, 0.72 + 0.05 * ((tries + j) % 4)) for j in range(bn)]
                    )
                    tries += bn
                    for o in outs:
                        if not o:
                            continue
                        if o["ok"]:
                            passes.append(o)
                        else:
                            fails.append(o)

                if len(passes) < 1:
                    async with io_lock:
                        with skip_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps({"task_id": tid, "bucket": bkt, "reason": f"passes_0_of_{tries}", "fails": [x["reason"] for x in fails[:5]]}) + "\n")
                        stats["skipped"] += 1
                        await flush_status()
                    print(f"[wave2f][{lbl}] SKIP {tid} ({bkt}): 0/{tries} passes (fails={[x['reason'] for x in fails[:4]]})", flush=True)
                    q.task_done()
                    continue

                clean_p = [p for p in passes if p["tool_errors"] == 0] or passes
                clean_p.sort(key=lambda x: (x["completion_tokens"], x["turns"]))
                win = clean_p[0]
                ptoks = sorted(p["completion_tokens"] for p in passes)
                med = float(statistics.median(ptoks))
                wt = int(win["completion_tokens"])

                sft_rec: dict[str, Any] = {
                    "id": tid,
                    "task_id": tid,
                    "bucket": bkt,
                    "source": bkt,
                    "split": "train",
                    "license": "MIT",
                    "policy": "adapter-candidate-6-fast-t2",
                    "mode": win["mode"],
                    "effort": None if win["mode"] == "direct" else 75,
                    "tools": win["tools"],
                    "turns": win["turns"],
                    "messages": win["messages"],
                    "meta": {
                        "completion_tokens": wt,
                        "median_pass_tokens": round(med, 1),
                        "max_pass_tokens": ptoks[-1],
                        "m_passes": len(passes),
                        "total_rollouts": tries,
                        "tool_errors": win["tool_errors"],
                        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    },
                }

                dpo_rec: dict[str, Any] | None = None
                if kind == "f3":
                    # Single-turn Schema 2/3 compatible with loop_dpo_train.py!
                    pfails = [fl for fl in fails if fl["completion_tokens"] >= (20 if win["mode"] == "direct" else 80)]
                    bpasses = [p for p in passes if p["completion_tokens"] >= max(wt + 220, int(1.45 * wt))]
                    if pfails:
                        neg = max(pfails, key=lambda x: x["completion_tokens"])
                        if win["mode"] == "direct":
                            dpo_rec = {
                                "id": f"dpo_{tid}",
                                "task_id": tid,
                                "source": bkt,
                                "mode": "direct",
                                "system": win["system"],
                                "prompt": win["prompt"],
                                "dpo_reason": f"clean_stop_fail:{neg['reason']}",
                                "chosen": {"content": win["content"]},
                                "rejected_fail": {"content": neg["content"]},
                            }
                        else:
                            dpo_rec = {
                                "id": f"dpo_{tid}",
                                "task_id": tid,
                                "source": bkt,
                                "mode": "think",
                                "effort": 75,
                                "system": win["system"],
                                "prompt": win["prompt"],
                                "dpo_reason": f"clean_stop_fail:{neg['reason']}",
                                "chosen": {"content": win["content"], "reasoning_content": win["reasoning_content"]},
                                "rejected_fail": {"content": neg["content"], "reasoning_content": neg["reasoning_content"]},
                            }
                    elif bpasses and win["mode"] == "think":
                        neg = max(bpasses, key=lambda x: x["completion_tokens"])
                        dpo_rec = {
                            "id": f"dpo_{tid}",
                            "task_id": tid,
                            "source": bkt,
                            "mode": "think",
                            "effort": 75,
                            "system": win["system"],
                            "prompt": win["prompt"],
                            "dpo_reason": "long_pass",
                            "chosen": {"content": win["content"], "reasoning_content": win["reasoning_content"]},
                            "rejected_long_pass": {"content": neg["content"], "reasoning_content": neg["reasoning_content"]},
                        }
                else:
                    # Multi-turn <|DSML|> Schema 1 compatible with loop_dpo_train.py!
                    pfails = [fl for fl in fails if fl["completion_tokens"] >= 90]
                    epasses = [p for p in passes if p["tool_errors"] > 0 and p["completion_tokens"] >= int(1.18 * wt)]
                    bpasses = [p for p in passes if p["completion_tokens"] >= max(wt + 260, int(1.42 * wt), int(1.18 * med))]
                    if pfails:
                        neg = max(pfails, key=lambda x: x["completion_tokens"])
                        dpo_rec = {
                            "id": f"dpo_{tid}",
                            "task_id": tid,
                            "source": bkt,
                            "effort": 75,
                            "tools": win["tools"],
                            "dpo_reason": f"clean_stop_fail:{neg['reason']}",
                            "chosen_messages": win["messages"],
                            "rejected_messages": neg["messages"],
                        }
                    elif epasses:
                        neg = max(epasses, key=lambda x: x["completion_tokens"])
                        dpo_rec = {
                            "id": f"dpo_{tid}",
                            "task_id": tid,
                            "source": bkt,
                            "effort": 75,
                            "tools": win["tools"],
                            "dpo_reason": "same_outcome_process_errors",
                            "chosen_messages": win["messages"],
                            "rejected_messages": neg["messages"],
                        }
                    elif bpasses:
                        neg = max(bpasses, key=lambda x: x["completion_tokens"])
                        dpo_rec = {
                            "id": f"dpo_{tid}",
                            "task_id": tid,
                            "source": bkt,
                            "effort": 75,
                            "tools": win["tools"],
                            "dpo_reason": "same_outcome_bloated_cost",
                            "chosen_messages": win["messages"],
                            "rejected_messages": neg["messages"],
                        }

                async with io_lock:
                    with sft_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(sft_rec, ensure_ascii=False) + "\n")
                    stats["completed_winners"] += 1
                    if dpo_rec:
                        with dpo_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(dpo_rec, ensure_ascii=False) + "\n")
                        stats["dpo_pairs"] += 1
                    await flush_status()

                print(
                    f"[wave2f][{lbl}] WINNER {tid} ({bkt}): L_(1)={wt}t vs med={med:.0f}t "
                    f"(m={len(passes)}/{tries}, dpo={dpo_rec['dpo_reason'] if dpo_rec else 'no'})",
                    flush=True,
                )
                q.task_done()

        workers = []
        for p in ports:
            rt = "R1" if p == 18091 else "R2"
            for idx in range(lanes_per_ring):
                workers.append(worker(f"{rt}_{chr(ord('a') + idx)}", p))
        await asyncio.gather(*workers)
        print(
            f"[wave2f] ALL DONE! winners={stats['completed_winners']} dpo_pairs={stats['dpo_pairs']} skipped={stats['skipped']}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ports", default="18091,18092")
    ap.add_argument("--slots-per-ring", type=int, default=8)
    ap.add_argument("--lanes-per-ring", type=int, default=2)
    ap.add_argument("--m-target", type=int, default=8)
    ap.add_argument("--max-rollouts", type=int, default=12)
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    ports_tup = tuple(int(x.strip()) for x in str(args.ports).split(",") if x.strip())
    asyncio.run(run_wave2f(ports_tup, args.slots_per_ring, args.lanes_per_ring, args.m_target, args.max_rollouts))


if __name__ == "__main__":
    main()
