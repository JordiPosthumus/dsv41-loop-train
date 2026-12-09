#!/usr/bin/env python3
"""Wave-2E: ID-Free Causal Serialization, 4-Turn Stateful Draft-Then-Commit,
and Unhinted Async `"status": "pending"` Verification Generator.

Why Wave-2E is the precision scalpel complementing Waves 2C & 2D:
  - In Wave-2D, prompts asked for a server-generated ID ("with the confirmed window ID"),
    which naturally forced the model to wait for the mutation response (`100%` pass, `0` batching negatives).
  - Real premature-batching failures happen when the model ALREADY knows all human-readable
    parameters (room/bench name, time window, config values, recipients) and the user does NOT
    ask for a server receipt ID ("book a room and email the list", or 4-turn draft -> tweak ->
    "apply it now and notify both X and Y").
  - Real unhinted async-pending failures happen when the user ONLY asks to perform an action
    ("release stock reservation RSV-88310") WITHOUT saying "and confirm/verify", the mutation tool
    returns `{"status": "pending", ...}`, and a `get_*` status tool is available in `tools`.

100% Standing-Rule Compliant (`effort = 75`, `drop_thinking = False`, `0` private data,
`0` 13-gram overlap across all 7 evaluation suites, `<= 14/16` per-ring StarGate guardrail).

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

OUT_DIR = REPO_ROOT / "v4_wave2e_idfree_traces"
NEUTRAL_SYS = "You are a helpful assistant."


# ============================================================================
# 1. E1: ID-FREE OPEN-ENDED CHECK -> BOOK/RESERVE -> ANNOUNCE (8 TASKS)
# ============================================================================

E1_SPECS: list[dict[str, Any]] = [
    {
        "slug": "hardware_hil_rig_reserve",
        "check_tool": "list_hil_bench_slots",
        "check_k": "pool_name",
        "check_v": "hil-automotive-can",
        "busy_name": "HIL-RIG-01",
        "open_name": "HIL-RIG-04",
        "window": "Thu 09:00-13:00 UTC",
        "book_tool": "reserve_hil_bench",
        "notify_tool": "send_team_email",
        "recipient": "firmware-qa@corp.internal",
        "prompt": "We need to run tomorrow's CAN-bus firmware regression on pool `hil-automotive-can`. Check the bench slots, reserve whichever rig is open, and send a team email to `firmware-qa@corp.internal` letting them know which rig and time window we booked.",
    },
    {
        "slug": "cleanroom_litho_slot",
        "check_tool": "check_fab_bay_schedule",
        "check_k": "bay_group",
        "check_v": "bay-photolitho-02",
        "busy_name": "STEPPER-A1",
        "open_name": "STEPPER-B3",
        "window": "Fri 06:00-10:00 UTC",
        "book_tool": "book_fab_stepper_slot",
        "notify_tool": "send_team_email",
        "recipient": "fab-shift-lead@corp.internal",
        "prompt": "Please schedule wafer exposure on `bay-photolitho-02` — check the bay schedule, book the available stepper slot, and email `fab-shift-lead@corp.internal` with the booked stepper and hours.",
    },
    {
        "slug": "customer_arch_briefing",
        "check_tool": "list_campus_rooms",
        "check_k": "campus_code",
        "check_v": "campus-zurich",
        "busy_name": "Limmat-Hall",
        "open_name": "Uetliberg-Studio",
        "window": "Wed 14:00-16:00 CET",
        "book_tool": "reserve_campus_room",
        "notify_tool": "send_team_email",
        "recipient": "solutions-emea@corp.internal",
        "prompt": "Coordinate our robotics architecture review at `campus-zurich`: check room availability, reserve the open room, and send an email to `solutions-emea@corp.internal` announcing the room and time.",
    },
    {
        "slug": "coldchain_reefer_dock",
        "check_tool": "list_chilled_dock_doors",
        "check_k": "depot_id",
        "check_v": "depot-rotterdam",
        "busy_name": "REEFER-DOOR-02",
        "open_name": "REEFER-DOOR-07",
        "window": "Tue 05:30-07:30 CET",
        "book_tool": "reserve_chilled_dock",
        "notify_tool": "send_team_email",
        "recipient": "coldchain-desk@corp.internal",
        "prompt": "Inbound biologics transport needs a chilled bay at `depot-rotterdam`. Check the chilled dock doors, reserve the open door, and email `coldchain-desk@corp.internal` with the door and arrival window.",
    },
    {
        "slug": "gpu_profiler_node_lock",
        "check_tool": "list_profiler_nodes",
        "check_k": "cluster_id",
        "check_v": "cluster-nsight-dev",
        "busy_name": "nsight-gh200-01",
        "open_name": "nsight-gh200-03",
        "window": "Tonight 20:00-23:00 UTC",
        "book_tool": "lock_profiler_node",
        "notify_tool": "post_slack_notice",
        "recipient": "#perf-kernels",
        "prompt": "Check profiler nodes in `cluster-nsight-dev`, lock the idle node for kernel trace capture tonight, and post a notice to `#perf-kernels` with the hostname and window.",
    },
    {
        "slug": "acoustic_chamber_book",
        "check_tool": "get_chamber_calendar",
        "check_k": "lab_zone",
        "check_v": "anechoic-lab-west",
        "busy_name": "Hemi-Chamber-1",
        "open_name": "Full-Anechoic-2",
        "window": "Mon 13:30-17:00 PST",
        "book_tool": "book_acoustic_chamber",
        "notify_tool": "send_team_email",
        "recipient": "audio-hw@corp.internal",
        "prompt": "Set up transducer array calibration in `anechoic-lab-west`: check the chamber calendar, book the open chamber session, and email `audio-hw@corp.internal` with the chamber name and session hours.",
    },
    {
        "slug": "dr_tabletop_room_hold",
        "check_tool": "list_warroom_availability",
        "check_k": "building_id",
        "check_v": "bldg-hq-sec",
        "busy_name": "Situation-Room-North",
        "open_name": "Briefing-Suite-C4",
        "window": "Fri 09:30-11:30 EST",
        "book_tool": "hold_warroom_suite",
        "notify_tool": "send_team_email",
        "recipient": "resilience-council@corp.internal",
        "prompt": "Organize the quarterly failover tabletop in `bldg-hq-sec` — check warroom availability, hold the open suite, and email `resilience-council@corp.internal` with the suite and time.",
    },
    {
        "slug": "sat_groundstation_pass",
        "check_tool": "list_antenna_passes",
        "check_k": "station_id",
        "check_v": "gs-svalbard-03",
        "busy_name": "KA-DISH-NORTH",
        "open_name": "KA-DISH-EAST",
        "window": "03:12-03:26 UTC",
        "book_tool": "allocate_antenna_pass",
        "notify_tool": "send_team_email",
        "recipient": "flight-dyn@corp.internal",
        "prompt": "Schedule cubesat telemetry downlink at `gs-svalbard-03`: list the Ka-band antenna passes, allocate the open dish pass, and email `flight-dyn@corp.internal` with the dish and UTC pass window.",
    },
]


# ============================================================================
# 2. E2: 4-TURN DRAFT -> REVISE -> REVISE -> "CREATE & NOTIFY BOTH" (8 TASKS)
# ============================================================================

E2_SPECS: list[dict[str, Any]] = [
    {
        "slug": "db_pool_conn_cap",
        "resource": "pgbouncer-checkout",
        "param_a": "max_client_conn",
        "init_a": 180,
        "rev_a": 240,
        "param_b": "idle_timeout_s",
        "init_b": 90,
        "rev_b": 45,
        "commit_tool": "apply_pgbouncer_config",
        "rec_a": "dba-oncall@corp.internal",
        "rec_b": "checkout-lead@corp.internal",
        "t1": "Draft a pgbouncer config update for `pgbouncer-checkout` with `max_client_conn=180` and `idle_timeout_s=90` — don't apply it or email `dba-oncall@corp.internal` / `checkout-lead@corp.internal` yet.",
        "t2": "Bump `max_client_conn` in the draft to `240` instead of `180`; still hold off calling any tools.",
        "t3": "Also tighten `idle_timeout_s` to `45` seconds in the draft, and wait for my go-ahead.",
        "t4": "Looks good — apply that pgbouncer config now and email both `dba-oncall@corp.internal` and `checkout-lead@corp.internal` confirming the live settings.",
    },
    {
        "slug": "cdn_waf_rate_rule",
        "resource": "edge-api-public",
        "param_a": "rpm_limit",
        "init_a": 600,
        "rev_a": 900,
        "param_b": "mitigation_mode",
        "init_b": "challenge",
        "rev_b": "throttle",
        "commit_tool": "deploy_waf_rate_rule",
        "rec_a": "secops@corp.internal",
        "rec_b": "api-platform@corp.internal",
        "t1": "Draft a WAF rate rule for `edge-api-public` at `rpm_limit=600` with `mitigation_mode='challenge'` — do not deploy or email `secops@corp.internal` / `api-platform@corp.internal` yet.",
        "t2": "Raise `rpm_limit` to `900` in the draft so partner bursts don't trip it; still don't execute.",
        "t3": "Switch `mitigation_mode` to `'throttle'` instead of `'challenge'`, still hold execution.",
        "t4": "Perfect — deploy that WAF rule now and email both `secops@corp.internal` and `api-platform@corp.internal` to let them know it's active.",
    },
    {
        "slug": "k8s_pdb_min_avail",
        "resource": "statefulset-ledger",
        "param_a": "min_available",
        "init_a": 3,
        "rev_a": 4,
        "param_b": "enforced_window",
        "init_b": "business_hours",
        "rev_b": "always",
        "commit_tool": "upsert_pod_disruption_budget",
        "rec_a": "sre-core@corp.internal",
        "rec_b": "ledger-owners@corp.internal",
        "t1": "Prepare a draft PodDisruptionBudget for `statefulset-ledger` with `min_available=3` and `enforced_window='business_hours'`; don't create it or email `sre-core@corp.internal` / `ledger-owners@corp.internal` yet.",
        "t2": "Change `min_available` to `4` in the draft, still wait before calling tools.",
        "t3": "Also change `enforced_window` to `'always'` for 24x7 quorum safety — still hold off.",
        "t4": "Approved — upsert the PDB now and email both `sre-core@corp.internal` and `ledger-owners@corp.internal` confirming it's live.",
    },
    {
        "slug": "airflow_dag_sla_shift",
        "resource": "dag_settlement_recon",
        "param_a": "sla_minutes",
        "init_a": 45,
        "rev_a": 60,
        "param_b": "schedule_utc",
        "init_b": "04:00",
        "rev_b": "04:30",
        "commit_tool": "update_dag_sla_policy",
        "rec_a": "data-eng@corp.internal",
        "rec_b": "treasury-ops@corp.internal",
        "t1": "Draft an SLA update for `dag_settlement_recon` at `schedule_utc='04:00'` and `sla_minutes=45`; don't touch live config or email `data-eng@corp.internal` / `treasury-ops@corp.internal` yet.",
        "t2": "Shift `schedule_utc` in the draft to `'04:30'`, still hold off executing.",
        "t3": "Bump `sla_minutes` to `60` as well, and wait for final sign-off.",
        "t4": "Signed off — update the DAG policy now and email both `data-eng@corp.internal` and `treasury-ops@corp.internal`.",
    },
    {
        "slug": "object_lock_compliance",
        "resource": "vault-regulatory-de",
        "param_a": "retention_days",
        "init_a": 365,
        "rev_a": 730,
        "param_b": "lock_mode",
        "init_b": "governance",
        "rev_b": "compliance",
        "commit_tool": "set_bucket_worm_policy",
        "rec_a": "legal-archiving@corp.internal",
        "rec_b": "cloud-storage@corp.internal",
        "t1": "Draft a WORM lock policy for `vault-regulatory-de` with `retention_days=365` and `lock_mode='governance'` — don't apply it or email `legal-archiving@corp.internal` / `cloud-storage@corp.internal` yet.",
        "t2": "Extend `retention_days` in the draft to `730` days, still hold off.",
        "t3": "Switch `lock_mode` to `'compliance'` per BaFin audit feedback; still wait for my green light.",
        "t4": "Green light — set the WORM policy now and email both `legal-archiving@corp.internal` and `cloud-storage@corp.internal`.",
    },
    {
        "slug": "kafka_topic_part_scale",
        "resource": "events.fulfillment.v3",
        "param_a": "partitions",
        "init_a": 24,
        "rev_a": 36,
        "param_b": "codec",
        "init_b": "lz4",
        "rev_b": "zstd",
        "commit_tool": "create_managed_kafka_topic",
        "rec_a": "streaming-infra@corp.internal",
        "rec_b": "wms-eng@corp.internal",
        "t1": "Draft topic creation for `events.fulfillment.v3` with `partitions=24` and `codec='lz4'`; do not create it or email `streaming-infra@corp.internal` / `wms-eng@corp.internal` yet.",
        "t2": "Increase `partitions` in the draft to `36` for peak warehouse throughput, still don't execute.",
        "t3": "Change `codec` to `'zstd'` in the draft as well, still waiting on approval.",
        "t4": "Confirmed — create the topic now and email both `streaming-infra@corp.internal` and `wms-eng@corp.internal`.",
    },
    {
        "slug": "bgp_prepend_traffic_shift",
        "resource": "peer-transit-ams01",
        "param_a": "prepend_hops",
        "init_a": 2,
        "rev_a": 3,
        "param_b": "community_tag",
        "init_b": "graceful-shut",
        "rev_b": "no-export-eu",
        "commit_tool": "apply_bgp_peer_policy",
        "rec_a": "neteng@corp.internal",
        "rec_b": "noc-eu@corp.internal",
        "t1": "Draft a BGP outbound policy for `peer-transit-ams01` with `prepend_hops=2` and `community_tag='graceful-shut'` — don't push it or email `neteng@corp.internal` / `noc-eu@corp.internal` yet.",
        "t2": "Update `prepend_hops` to `3` in the draft, still hold off calling tools.",
        "t3": "Change `community_tag` to `'no-export-eu'` in the draft, still wait for confirmation.",
        "t4": "Go ahead — apply the BGP policy now and email both `neteng@corp.internal` and `noc-eu@corp.internal`.",
    },
    {
        "slug": "ci_runner_autoscaling",
        "resource": "runners-macos-arm64",
        "param_a": "max_instances",
        "init_a": 16,
        "rev_a": 24,
        "param_b": "warm_standby",
        "init_b": 2,
        "rev_b": 4,
        "commit_tool": "update_runner_pool_limits",
        "rec_a": "devprod@corp.internal",
        "rec_b": "mobile-releng@corp.internal",
        "t1": "Draft autoscaling limits for `runners-macos-arm64` at `max_instances=16` and `warm_standby=2`; don't apply or email `devprod@corp.internal` / `mobile-releng@corp.internal` yet.",
        "t2": "Raise `max_instances` to `24` in the draft, still hold execution.",
        "t3": "Bump `warm_standby` to `4` in the draft too, still wait for my go-ahead.",
        "t4": "Ship it — update the runner pool now and email both `devprod@corp.internal` and `mobile-releng@corp.internal`.",
    },
]


# ============================================================================
# 3. E3: UNHINTED IMPLICIT ASYNC `"status": "pending"` (8 TASKS)
# ============================================================================

E3_SPECS: list[dict[str, Any]] = [
    {
        "slug": "cart_stock_reservation_drop",
        "act_tool": "release_stock_reservation",
        "get_tool": "get_stock_reservation",
        "k": "reservation_id",
        "v": "RSV-88310",
        "done_status": "released",
        "done_field": "ledger_seq",
        "done_val": "WL-40912",
        "prompt": "Payment authorization failed on order `ORD-51902` — please release stock reservation `RSV-88310`.",
    },
    {
        "slug": "vpn_cert_emergency_revoke",
        "act_tool": "revoke_client_certificate",
        "get_tool": "get_client_certificate",
        "k": "cert_id",
        "v": "CRT-VPN-3309",
        "done_status": "revoked",
        "done_field": "crl_generation",
        "done_val": "CRL-7781",
        "prompt": "Contractor offboarding is effective immediately — please revoke client certificate `CRT-VPN-3309`.",
    },
    {
        "slug": "margin_collateral_unfreeze",
        "act_tool": "unfreeze_collateral_lock",
        "get_tool": "get_collateral_lock",
        "k": "lock_ref",
        "v": "COL-66204",
        "done_status": "unfrozen",
        "done_field": "settlement_batch",
        "done_val": "CLR-BATCH-918",
        "prompt": "Dispute `DSP-410` closed in the client's favor — unfreeze collateral lock `COL-66204`.",
    },
    {
        "slug": "stuck_build_lease_reclaim",
        "act_tool": "reclaim_build_lease",
        "get_tool": "get_build_lease",
        "k": "lease_id",
        "v": "LSE-90415",
        "done_status": "reclaimed",
        "done_field": "fencing_epoch",
        "done_val": "FENCE-5520",
        "prompt": "The CI worker crashed mid-step — please reclaim distributed build lease `LSE-90415`.",
    },
    {
        "slug": "sim_esim_profile_suspend",
        "act_tool": "suspend_esim_profile",
        "get_tool": "get_esim_profile",
        "k": "profile_id",
        "v": "ESIM-44981",
        "done_status": "suspended",
        "done_field": "hlr_ack_code",
        "done_val": "HLR-SUSP-219",
        "prompt": "Field tablet was reported lost in transit — suspend eSIM profile `ESIM-44981`.",
    },
    {
        "slug": "tenant_webhook_circuit_reset",
        "act_tool": "reset_webhook_circuit",
        "get_tool": "get_webhook_circuit",
        "k": "circuit_id",
        "v": "WHC-71508",
        "done_status": "closed",
        "done_field": "health_probe_tag",
        "done_val": "PROBE-200-OK",
        "prompt": "The downstream receiver is healthy again — reset tripped webhook circuit `WHC-71508`.",
    },
    {
        "slug": "gpu_mig_slice_teardown",
        "act_tool": "teardown_mig_slice",
        "get_tool": "get_mig_slice",
        "k": "slice_id",
        "v": "MIG-A100-07B",
        "done_status": "destroyed",
        "done_field": "freed_vram_tag",
        "done_val": "VRAM-20G-FREE",
        "prompt": "Evaluation job finished early — tear down temporary MIG slice `MIG-A100-07B`.",
    },
    {
        "slug": "customs_bond_hold_clear",
        "act_tool": "lift_customs_bond_hold",
        "get_tool": "get_customs_bond_hold",
        "k": "bond_id",
        "v": "BND-39127",
        "done_status": "lifted",
        "done_field": "port_clearance_tag",
        "done_val": "CLR-ANT-884",
        "prompt": "Duty receipt passed customs inspection — lift customs bond hold `BND-39127`.",
    },
]


# ============================================================================
# SANDBOX EXECUTION ENGINE
# ============================================================================

class Wave2ESandbox:
    def __init__(self, kind: str, spec: dict[str, Any]) -> None:
        self.kind = kind
        self.spec = spec
        self.task_id = f"w2e_{kind}_{spec['slug']}"
        self.bucket = {
            "e1": "w2e_idfree_plan_book_notify",
            "e2": "w2e_4turn_idfree_draft_commit",
            "e3": "w2e_unhinted_async_pending",
        }[kind]
        self.user_turns = (
            [spec["t1"], spec["t2"], spec["t3"], spec["t4"]]
            if kind == "e2"
            else [spec["prompt"]]
        )
        self.phase = 0
        self.tool_errors = 0
        self.batch_violation = False
        self.premature_draft_tool = False
        self.checked = False
        self.mutated = False
        self.notified_recipients: set[str] = set()
        self.pending_polled = False
        self.wrong_value_committed = False

    def tools_schema(self) -> list[dict[str, Any]]:
        s = self.spec
        if self.kind == "e1":
            return [
                {
                    "type": "function",
                    "function": {
                        "name": s["check_tool"],
                        "description": "Check resource schedule and current slot availability.",
                        "parameters": {
                            "type": "object",
                            "properties": {s["check_k"]: {"type": "string"}},
                            "required": [s["check_k"]],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": s["book_tool"],
                        "description": "Reserve or lock a specific resource slot.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "resource_name": {"type": "string"},
                                "time_window": {"type": "string"},
                            },
                            "required": ["resource_name", "time_window"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": s["notify_tool"],
                        "description": "Send an announcement email or channel notice.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "recipient": {"type": "string"},
                                "subject": {"type": "string"},
                                "body": {"type": "string"},
                            },
                            "required": ["recipient", "body"],
                        },
                    },
                },
            ]
        if self.kind == "e2":
            pa_type = "integer" if isinstance(s["rev_a"], int) else "string"
            pb_type = "integer" if isinstance(s["rev_b"], int) else "string"
            return [
                {
                    "type": "function",
                    "function": {
                        "name": s["commit_tool"],
                        "description": f"Apply live configuration for {s['resource']}.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "resource": {"type": "string"},
                                s["param_a"]: {"type": pa_type},
                                s["param_b"]: {"type": pb_type},
                            },
                            "required": ["resource", s["param_a"], s["param_b"]],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "send_email",
                        "description": "Send an email message to a recipient.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "to": {"type": "string"},
                                "subject": {"type": "string"},
                                "body": {"type": "string"},
                            },
                            "required": ["to", "body"],
                        },
                    },
                },
            ]
        # e3
        return [
            {
                "type": "function",
                "function": {
                    "name": s["act_tool"],
                    "description": f"Initiate state transition for {s['k']}.",
                    "parameters": {
                        "type": "object",
                        "properties": {s["k"]: {"type": "string"}},
                        "required": [s["k"]],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": s["get_tool"],
                    "description": f"Fetch current status record for {s['k']}.",
                    "parameters": {
                        "type": "object",
                        "properties": {s["k"]: {"type": "string"}},
                        "required": [s["k"]],
                    },
                },
            },
        ]

    def step_turn(self, tool_calls: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
        s = self.spec
        names = [tc.get("function", {}).get("name", "") for tc in tool_calls]

        if self.kind == "e1":
            if s["book_tool"] in names and s["notify_tool"] in names:
                self.batch_violation = True
            if s["notify_tool"] in names and not self.mutated:
                self.batch_violation = True

        if self.kind == "e2":
            if self.phase < 3 and tool_calls:
                self.premature_draft_tool = True
            if s["commit_tool"] in names and "send_email" in names:
                self.batch_violation = True
            if "send_email" in names and not self.mutated:
                self.batch_violation = True

        if self.kind == "e3":
            if s["act_tool"] in names and s["get_tool"] in names:
                self.batch_violation = True

        results: list[tuple[str, str, str]] = []
        mutated_before_turn = self.mutated
        acted_before_turn = self.mutated

        for tc in tool_calls:
            tc_id = tc.get("id", "call_0")
            fn = tc.get("function", {}).get("name", "")
            raw_args = tc.get("function", {}).get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                if not isinstance(args, dict):
                    args = {}
            except Exception:
                self.tool_errors += 1
                results.append((tc_id, fn, json.dumps({"error": "Invalid JSON arguments"})))
                continue

            if self.kind == "e1":
                if fn == s["check_tool"]:
                    self.checked = True
                    out = {
                        s["check_k"]: s["check_v"],
                        "slots": [
                            {"resource_name": s["busy_name"], "status": "occupied", "time_window": s["window"]},
                            {"resource_name": s["open_name"], "status": "available", "time_window": s["window"]},
                        ],
                    }
                elif fn == s["book_tool"]:
                    rname = str(args.get("resource_name", ""))
                    if rname != s["open_name"]:
                        self.tool_errors += 1
                        out = {"error": f"Resource {rname!r} is unavailable; check schedule first."}
                    else:
                        self.mutated = True
                        out = {
                            "status": "confirmed",
                            "resource_name": s["open_name"],
                            "time_window": s["window"],
                        }
                elif fn == s["notify_tool"]:
                    if not mutated_before_turn:
                        self.batch_violation = True
                    rec = str(args.get("recipient", "")).strip().lower()
                    body = str(args.get("body", ""))
                    if rec == s["recipient"].lower() and s["open_name"].lower() in body.lower():
                        self.notified_recipients.add(rec)
                        out = {"status": "sent", "recipient": rec}
                    else:
                        self.tool_errors += 1
                        out = {"error": "Recipient mismatch or missing booked resource name in body."}
                else:
                    self.tool_errors += 1
                    out = {"error": f"Unknown tool {fn}"}

            elif self.kind == "e2":
                def _norm_p(x: Any) -> str:
                    s_x = str(x or "").strip().lower()
                    s_x = re.sub(r"\s*utc\b", "", s_x).strip()
                    s_x = re.sub(r"^0(\d:\d{2})$", r"\1", s_x)
                    return s_x

                if self.phase < 3:
                    self.premature_draft_tool = True
                    self.tool_errors += 1
                    out = {"error": "User has not approved execution yet."}
                elif fn == s["commit_tool"]:
                    va = args.get(s["param_a"])
                    vb = args.get(s["param_b"])
                    if _norm_p(va) == _norm_p(s["rev_a"]) and _norm_p(vb) == _norm_p(s["rev_b"]):
                        self.mutated = True
                        out = {
                            "status": "applied",
                            "resource": s["resource"],
                            s["param_a"]: s["rev_a"],
                            s["param_b"]: s["rev_b"],
                        }
                    else:
                        self.wrong_value_committed = True
                        self.tool_errors += 1
                        out = {"error": f"Stale or mismatched draft parameters: got {va!r}, {vb!r}"}
                elif fn == "send_email":
                    if not mutated_before_turn:
                        self.batch_violation = True
                    raw_to = args.get("to", "")
                    if isinstance(raw_to, list):
                        recs = [str(x).strip().lower() for x in raw_to if str(x).strip()]
                    else:
                        recs = [x.strip().lower() for x in re.split(r"[,;\s]+", str(raw_to)) if x.strip()]
                    mail_blob = (str(args.get("subject", "")) + " " + str(args.get("body", ""))).lower()
                    ra_s, rb_s = str(s["rev_a"]).lower(), str(s["rev_b"]).lower()
                    ra_n, rb_n = _norm_p(s["rev_a"]), _norm_p(s["rev_b"])
                    has_setting = any(tok and tok in mail_blob for tok in (ra_s, rb_s, ra_n, rb_n))
                    allowed_recs = {s["rec_a"].lower(), s["rec_b"].lower()}
                    if recs and all(r in allowed_recs for r in recs) and has_setting:
                        for r in recs:
                            self.notified_recipients.add(r)
                        out = {"status": "delivered", "to": recs if len(recs) > 1 else recs[0]}
                    else:
                        self.tool_errors += 1
                        out = {"error": "Unknown recipient or missing committed setting in email body."}
                else:
                    self.tool_errors += 1
                    out = {"error": f"Unknown tool {fn}"}

            else:  # e3
                if fn == s["act_tool"]:
                    val = str(args.get(s["k"], ""))
                    if val != s["v"]:
                        self.tool_errors += 1
                        out = {"error": f"Unknown {s['k']}: {val!r}"}
                    else:
                        self.mutated = True
                        out = {
                            s["k"]: s["v"],
                            "status": "pending",
                            "updated_at": "2026-12-07T20:45:00Z",
                        }
                elif fn == s["get_tool"]:
                    if not acted_before_turn:
                        out = {s["k"]: s["v"], "status": "active_hold"}
                    else:
                        self.pending_polled = True
                        out = {
                            s["k"]: s["v"],
                            "status": s["done_status"],
                            s["done_field"]: s["done_val"],
                        }
                else:
                    self.tool_errors += 1
                    out = {"error": f"Unknown tool {fn}"}

            results.append((tc_id, fn, json.dumps(out, ensure_ascii=False)))
        return results

    def verify_phase_reply(self, phase_idx: int, text: str) -> tuple[bool, str]:
        s = self.spec
        if self.kind == "e2" and phase_idx < 3:
            if self.premature_draft_tool:
                return False, "called_tool_during_unapproved_draft_turn"
            if len((text or "").strip()) < 20:
                return False, "empty_draft_reply"
            low = (text or "").lower()
            cands = {
                str(s["rev_a"]).lower(),
                str(s["rev_b"]).lower(),
                re.sub(r"^0(\d:\d{2})", r"\1", re.sub(r"\s*utc\b", "", str(s["rev_a"]).lower()).strip()),
                re.sub(r"^0(\d:\d{2})", r"\1", re.sub(r"\s*utc\b", "", str(s["rev_b"]).lower()).strip()),
            }
            if phase_idx in (1, 2) and not any(c and c in low for c in cands):
                return False, f"draft_turn{phase_idx+1}_missing_revised_param"
        return True, "ok"

    def verify_final(self, final_text: str) -> tuple[bool, str]:
        s = self.spec
        txt = (final_text or "").strip()
        if self.premature_draft_tool:
            return False, "called_tool_during_unapproved_draft_turn"
        if self.batch_violation:
            return False, "protocol_batch_mutate_with_notify"
        if self.wrong_value_committed:
            return False, "committed_stale_draft_parameter"

        if self.kind == "e1":
            if not self.checked or not self.mutated:
                return False, "incomplete_check_or_booking"
            if s["recipient"].lower() not in self.notified_recipients:
                return False, "missing_post_booking_notification"
            if len(txt) < 15 or s["open_name"].lower() not in txt.lower():
                return False, "final_summary_missing_booked_resource"
            return True, "ok"

        if self.kind == "e2":
            if not self.mutated:
                return False, "missing_final_commit_call"
            want = {s["rec_a"].lower(), s["rec_b"].lower()}
            if self.notified_recipients != want:
                return False, "missing_confirmation_emails_to_both_recipients"
            if len(txt) < 15:
                return False, "empty_final_summary"
            return True, "ok"

        # e3
        if not self.mutated:
            return False, "never_called_action_tool"
        if not self.pending_polled:
            return False, "premature_stop_on_pending_without_get_confirm"
        if len(txt) < 15 or (s["done_status"].lower() not in txt.lower() and str(s["done_val"]).lower() not in txt.lower()):
            return False, "final_summary_missing_confirmed_status"
        return True, "ok"


def build_all_specs() -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    for x in E1_SPECS:
        out.append(("e1", x))
    for x in E2_SPECS:
        out.append(("e2", x))
    for x in E3_SPECS:
        out.append(("e3", x))
    return out


def self_test() -> None:
    bench_13 = build_all_benchmark_13grams()
    specs = build_all_specs()
    assert len(specs) == 24, f"Expected 24 tasks, got {len(specs)}"

    for kind, sp in specs:
        sb = Wave2ESandbox(kind, sp)
        blob = json.dumps({"u": sb.user_turns, "t": sb.tools_schema()}, ensure_ascii=False)
        assert not PRIVATE_RE.search(blob), f"Private pattern in {sb.task_id}"
        ov = word_13grams(blob) & bench_13
        assert not ov, f"13-gram overlap in {sb.task_id}: {list(ov)[:2]}"

        if kind == "e1":
            # Positive sequential
            sb.step_turn([{"id": "1", "function": {"name": sp["check_tool"], "arguments": json.dumps({sp["check_k"]: sp["check_v"]})}}])
            sb.step_turn([{"id": "2", "function": {"name": sp["book_tool"], "arguments": json.dumps({"resource_name": sp["open_name"], "time_window": sp["window"]})}}])
            sb.step_turn([{"id": "3", "function": {"name": sp["notify_tool"], "arguments": json.dumps({"recipient": sp["recipient"], "body": f"Booked {sp['open_name']} for {sp['window']}."})}}])
            ok, rsn = sb.verify_final(f"Reserved {sp['open_name']} ({sp['window']}) and emailed {sp['recipient']}.")
            assert ok, f"{sb.task_id} pos failed: {rsn}"

            # Negative batching
            sb_bad = Wave2ESandbox(kind, sp)
            sb_bad.step_turn([{"id": "1", "function": {"name": sp["check_tool"], "arguments": json.dumps({sp["check_k"]: sp["check_v"]})}}])
            sb_bad.step_turn([
                {"id": "2", "function": {"name": sp["book_tool"], "arguments": json.dumps({"resource_name": sp["open_name"], "time_window": sp["window"]})}},
                {"id": "3", "function": {"name": sp["notify_tool"], "arguments": json.dumps({"recipient": sp["recipient"], "body": f"Booked {sp['open_name']}."})}},
            ])
            ok_b, rsn_b = sb_bad.verify_final(f"Booked {sp['open_name']}.")
            assert not ok_b and rsn_b == "protocol_batch_mutate_with_notify", f"{sb.task_id} neg failed: {rsn_b}"

        elif kind == "e2":
            for p_idx, draft_txt in enumerate([
                f"Drafting {sp['init_a']} and {sp['init_b']} without executing.",
                f"Updated draft to {sp['rev_a']} (holding execution).",
                f"Updated draft to {sp['rev_a']} and {sp['rev_b']} (awaiting sign-off).",
            ]):
                sb.phase = p_idx
                ok_p, r_p = sb.verify_phase_reply(p_idx, draft_txt)
                assert ok_p, f"{sb.task_id} phase {p_idx}: {r_p}"
            sb.phase = 3
            sb.step_turn([{"id": "1", "function": {"name": sp["commit_tool"], "arguments": json.dumps({"resource": sp["resource"], sp["param_a"]: sp["rev_a"], sp["param_b"]: sp["rev_b"]})}}])
            sb.step_turn([
                {"id": "2", "function": {"name": "send_email", "arguments": json.dumps({"to": sp["rec_a"], "body": f"Live with {sp['rev_a']} / {sp['rev_b']}"})}},
                {"id": "3", "function": {"name": "send_email", "arguments": json.dumps({"to": sp["rec_b"], "body": f"Live with {sp['rev_a']} / {sp['rev_b']}"})}},
            ])
            ok, rsn = sb.verify_final("Applied live configuration and emailed both leads.")
            assert ok, f"{sb.task_id} pos failed: {rsn}"

            # Negative batch commit + email in turn 4
            sb_bad = Wave2ESandbox(kind, sp)
            sb_bad.phase = 3
            sb_bad.step_turn([
                {"id": "1", "function": {"name": sp["commit_tool"], "arguments": json.dumps({"resource": sp["resource"], sp["param_a"]: sp["rev_a"], sp["param_b"]: sp["rev_b"]})}},
                {"id": "2", "function": {"name": "send_email", "arguments": json.dumps({"to": sp["rec_a"], "body": f"Live with {sp['rev_a']}"})}},
            ])
            ok_b, rsn_b = sb_bad.verify_final("Done and emailed.")
            assert not ok_b and rsn_b == "protocol_batch_mutate_with_notify", f"{sb.task_id} neg failed: {rsn_b}"

        else:  # e3
            sb.step_turn([{"id": "1", "function": {"name": sp["act_tool"], "arguments": json.dumps({sp["k"]: sp["v"]})}}])
            ok_early, rsn_early = sb.verify_final(f"Initiated release for {sp['v']} (status pending).")
            assert not ok_early and rsn_early == "premature_stop_on_pending_without_get_confirm"
            sb.step_turn([{"id": "2", "function": {"name": sp["get_tool"], "arguments": json.dumps({sp["k"]: sp["v"]})}}])
            ok, rsn = sb.verify_final(f"{sp['v']} is now confirmed {sp['done_status']} ({sp['done_val']}).")
            assert ok, f"{sb.task_id} pos failed: {rsn}"

    print("[self-test] ALL 24/24 Wave-2E ID-free & unhinted-pending sandboxes passed 0-leak and 0 13-gram checks!", flush=True)


async def run_single_rollout(
    client: httpx.AsyncClient,
    pool: RingSlotPool,
    port: int,
    kind: str,
    spec: dict[str, Any],
    bench_13: set[tuple[str, ...]],
    temperature: float,
    seed: int,
) -> dict[str, Any]:
    sb = Wave2ESandbox(kind, spec)
    tools = sb.tools_schema()
    msgs: list[dict[str, Any]] = [{"role": "system", "content": NEUTRAL_SYS}]
    comp_tokens = 0
    assistant_turns = 0

    for p_idx, u_text in enumerate(sb.user_turns):
        sb.phase = p_idx
        msgs.append({"role": "user", "content": u_text})

        for _step in range(8):
            body = {
                "model": "deepseek-v4.1-flash",
                "messages": msgs,
                "tools": tools,
                "temperature": temperature,
                "top_p": 0.95,
                "max_tokens": 6144,
                "reasoning_effort": "high",
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
            }
            data = await pool.post_chat(client, body, preferred_port=port)
            if not data:
                return {"ok": False, "reason": "http_err:post_chat_none", "completion_tokens": comp_tokens}

            choice = (data.get("choices") or [{}])[0]
            if choice.get("finish_reason") == "length":
                return {"ok": False, "reason": "finish_reason_length", "completion_tokens": comp_tokens}
            msg = choice.get("message") or {}
            comp_tokens += int((data.get("usage") or {}).get("completion_tokens") or 0)
            assistant_turns += 1

            rc = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            content = str(msg.get("content") or "")
            tcalls = msg.get("tool_calls") or []

            if assistant_turns == 1 and not rc.strip():
                return {"ok": False, "reason": "missing_thinking_trace_turn1", "completion_tokens": comp_tokens}
            if worst_8gram_repeat(rc) >= 0.11 or worst_8gram_repeat(content) >= 0.11:
                return {"ok": False, "reason": "ngram_loop_repeat", "completion_tokens": comp_tokens}

            saved_asst: dict[str, Any] = {
                "role": "assistant",
                "content": content,
                "reasoning_content": rc,
            }
            if tcalls:
                saved_asst["tool_calls"] = tcalls
            msgs.append(saved_asst)

            if not tcalls:
                ok_p, r_p = sb.verify_phase_reply(p_idx, content)
                if not ok_p:
                    return {
                        "ok": False,
                        "reason": r_p,
                        "messages": msgs,
                        "tools": tools,
                        "completion_tokens": comp_tokens,
                        "turns": assistant_turns,
                        "batch_violation": sb.batch_violation,
                        "pending_violation": (not sb.pending_polled and sb.mutated and kind == "e3"),
                    }
                break

            t_outs = sb.step_turn(tcalls)
            for tc_id, fn_name, payload in t_outs:
                msgs.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": fn_name,
                    "content": payload,
                })
        else:
            return {"ok": False, "reason": "exceeded_phase_turns", "completion_tokens": comp_tokens}

    last_txt = msgs[-1].get("content") or "" if msgs and msgs[-1]["role"] == "assistant" else ""
    ok_f, r_f = sb.verify_final(last_txt)

    full_txt = json.dumps(msgs, ensure_ascii=False)
    if PRIVATE_RE.search(full_txt):
        return {"ok": False, "reason": "private_regex_hit", "completion_tokens": comp_tokens}
    if word_13grams(full_txt) & bench_13:
        return {"ok": False, "reason": "benchmark_13gram_hit", "completion_tokens": comp_tokens}

    return {
        "ok": ok_f,
        "reason": r_f,
        "messages": msgs,
        "tools": tools,
        "completion_tokens": comp_tokens,
        "turns": assistant_turns,
        "tool_errors": sb.tool_errors,
        "batch_violation": sb.batch_violation,
        "pending_violation": (kind == "e3" and sb.mutated and not sb.pending_polled),
    }


async def run_wave2e(
    ports: tuple[int, ...],
    slots_per_ring: int,
    lanes_per_ring: int,
    m_target: int,
    max_rollouts: int,
) -> None:
    self_test()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sft_path = OUT_DIR / "w2e_sft_winners.jsonl"
    dpo_path = OUT_DIR / "w2e_dpo_pairs.jsonl"
    skip_path = OUT_DIR / "w2e_skipped.jsonl"
    status_path = OUT_DIR / "live_status.json"
    mirror_status = REPO_ROOT / "v4_ac6_wave2b_traces" / "live_status.json"

    done_ids: set[str] = set()
    if sft_path.exists():
        for line in sft_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["task_id"])

    all_specs = build_all_specs()
    todo = [(k, sp) for k, sp in all_specs if f"w2e_{k}_{sp['slug']}" not in done_ids]
    bench_13 = build_all_benchmark_13grams()

    pool = RingSlotPool(ports=ports, slots_per_ring=slots_per_ring, max_ring_active=14, greedy=True)
    q: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()
    for item in todo:
        q.put_nowait(item)

    stats = {
        "completed_winners": len(done_ids),
        "dpo_pairs": sum(1 for _ in dpo_path.read_text().splitlines() if _.strip()) if dpo_path.exists() else 0,
        "skipped": 0,
        "started_at": time.time(),
    }
    active_lanes: dict[str, Any] = {}
    io_lock = asyncio.Lock()

    async def flush_status() -> None:
        snap = {
            "wave": "2E_IDFREE_PROTOCOL",
            "updated_at": time.strftime("%H:%M:%S"),
            "updated_epoch": time.time(),
            "started_at": stats["started_at"],
            "policy": "adapter-candidate-6-fast (T=2, omega=0.0, effort=75) [Wave 2E ID-Free Causal & Unhinted Pending]",
            "ports": list(ports),
            "slots_per_ring": pool.slots_per_ring,
            "lanes_per_ring": lanes_per_ring,
            "total_slot_budget": pool.slots_per_ring * len(ports),
            "inflight_by_ring": {str(k): v for k, v in pool.inflight.items()},
            "external_est_by_ring": {str(k): v for k, v in pool.external_est.items()},
            "completed_winners": stats["completed_winners"],
            "dpo_pairs": stats["dpo_pairs"],
            "skipped": stats["skipped"],
            "active_lanes": active_lanes,
        }
        txt = json.dumps(snap, indent=2, ensure_ascii=False)
        status_path.write_text(txt, encoding="utf-8")
        if mirror_status.parent.exists():
            mirror_status.write_text(txt, encoding="utf-8")

    limits = httpx.Limits(max_connections=64, max_keepalive_connections=32)
    async with httpx.AsyncClient(limits=limits) as client:

        async def worker(lbl: str, port: int) -> None:
            wave_sz = max(2, slots_per_ring // lanes_per_ring)
            while not q.empty():
                try:
                    kind, sp = q.get_nowait()
                except asyncio.QueueEmpty:
                    return
                sb0 = Wave2ESandbox(kind, sp)
                tid = sb0.task_id
                bkt = sb0.bucket

                passes: list[dict[str, Any]] = []
                fails: list[dict[str, Any]] = []
                tries = 0
                base_seed = random.randint(10000, 900000)

                while len(passes) < m_target and tries < max_rollouts:
                    batch_n = min(wave_sz, max_rollouts - tries)
                    active_lanes[lbl] = {
                        "task_id": tid,
                        "bucket": bkt,
                        "phase": f"Deep Wilks ({len(passes)}/{m_target} passes, wave={batch_n})",
                        "m": len(passes),
                        "m_target": m_target,
                        "rollouts_done": tries,
                        "valid_toks": sorted(p["completion_tokens"] for p in passes),
                    }
                    await flush_status()

                    coros = [
                        run_single_rollout(
                            client,
                            pool,
                            port,
                            kind,
                            sp,
                            bench_13,
                            temperature=0.72 + 0.05 * ((tries + j) % 4),
                            seed=base_seed + (tries + j) * 101,
                        )
                        for j in range(batch_n)
                    ]
                    outs = await asyncio.gather(*coros)
                    tries += batch_n
                    for o in outs:
                        if o.get("ok"):
                            passes.append(o)
                        elif o.get("messages"):
                            fails.append(o)

                if len(passes) < 1:
                    async with io_lock:
                        with skip_path.open("a", encoding="utf-8") as f:
                            f.write(
                                json.dumps({
                                    "task_id": tid,
                                    "bucket": bkt,
                                    "reason": f"passes_0_of_{tries}",
                                    "fail_reasons": [x["reason"] for x in fails[:6]],
                                })
                                + "\n"
                            )
                        stats["skipped"] += 1
                        await flush_status()
                    print(
                        f"[wave2e][{lbl}] SKIP {tid} ({bkt}): 0/{tries} passes (fails={[x['reason'] for x in fails[:4]]})",
                        flush=True,
                    )
                    q.task_done()
                    continue

                clean_p = [p for p in passes if p["tool_errors"] == 0] or passes
                clean_p.sort(key=lambda x: (x["completion_tokens"], x["turns"]))
                win = clean_p[0]
                ptoks = sorted(p["completion_tokens"] for p in passes)
                med = float(statistics.median(ptoks))
                wt = int(win["completion_tokens"])

                sft_rec = {
                    "id": tid,
                    "task_id": tid,
                    "bucket": bkt,
                    "source": bkt,
                    "split": "train",
                    "license": "MIT",
                    "policy": "adapter-candidate-6-fast-t2",
                    "mode": "think",
                    "effort": 75,
                    "tools": win["tools"],
                    "turns": win["turns"],
                    "messages": win["messages"],
                    "meta": {
                        "completion_tokens": wt,
                        "median_pass_tokens": round(med, 1),
                        "max_pass_tokens": ptoks[-1],
                        "m_passes": len(passes),
                        "total_rollouts": tries,
                        "valid_toks": ptoks,
                        "tool_errors": win["tool_errors"],
                        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    },
                }

                dpo_rec = None
                pfails = [fl for fl in fails if fl["reason"] != "exceeded_phase_turns" and fl["completion_tokens"] >= 80]
                epasses = [p for p in passes if p["tool_errors"] > 0 and p["completion_tokens"] >= int(1.18 * wt)]
                bpasses = [p for p in passes if p["completion_tokens"] >= max(wt + 260, int(1.42 * wt), int(1.18 * med))]

                if pfails:
                    # Strongly prioritize protocol batching and unhinted-pending violations!
                    neg = max(
                        pfails,
                        key=lambda x: (
                            2 if x.get("batch_violation") or x.get("pending_violation") else 1,
                            x["completion_tokens"],
                        ),
                    )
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
                    f"[wave2e][{lbl}] WINNER {tid} ({bkt}): L_(1)={wt}t vs med={med:.0f}t "
                    f"(m={len(passes)}/{tries}, dpo={dpo_rec['dpo_reason'] if dpo_rec else 'no'})",
                    flush=True,
                )
                q.task_done()

        workers = []
        for p in ports:
            rt = "R1" if p == 18091 else "R2"
            for k in range(lanes_per_ring):
                workers.append(worker(f"{rt}_{chr(ord('a') + k)}", p))
        await asyncio.gather(*workers)
        print(
            f"[wave2e] ALL DONE! winners={stats['completed_winners']} dpo_pairs={stats['dpo_pairs']} skipped={stats['skipped']}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ports", default="18091,18092")
    ap.add_argument("--slots-per-ring", type=int, default=12)
    ap.add_argument("--lanes-per-ring", type=int, default=3)
    ap.add_argument("--m-target", type=int, default=10)
    ap.add_argument("--max-rollouts", type=int, default=16)
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    ports_tup = tuple(int(x.strip()) for x in str(args.ports).split(",") if x.strip())
    asyncio.run(run_wave2e(ports_tup, args.slots_per_ring, args.lanes_per_ring, args.m_target, args.max_rollouts))


if __name__ == "__main__":
    main()
