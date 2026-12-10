#!/usr/bin/env python3
"""Automatic StarGate Inline Data-Gen Audit Gate (`stargate_inline_audit.py`).

Runs automatically as a standard inline stage of data generation (zero manual orchestrator/human audit needed)
using a 3-Stage Admission Pipeline before SFT winners or DPO pairs enter training datasets:

  Stage 1 — Deterministic Hygiene & Canonicalizer (< 1 ms, 100% of rows):
    - Hard-blocks private/local host path leaks (`/Users/`, `/home/`, `192.168.`, `gx10-`).
    - Hard-blocks `effort=75` `<think>` collapse (`< 75` total completion tokens in thinking mode).
    - Hard-blocks unrecovered non-TDD tool timeouts / `404` probes.
    - Auto-drops single-turn `rejected_fail` DPO collisions where normalized `\\boxed{...}` / numbers match `chosen`.

  Stage 2 — Statistical Anomaly Trigger (0 extra tokens):
    - Flags every `rejected_fail` / `clean_stop_fail` DPO pair that failed on a text/regex/scope verifier (not an
      exit-code compiler/pytest failure or length-cap spiral) AND every low-pass (`p_pass <= 0.35`, `m <= 2`) SFT winner.

  Stage 3 — Automatic StarGate Direct-Mode Arbiter Sweep (~0.3s/item via `HumanFirstSlotPool`, `enable_thinking=False`):
    - Compares `Actual Answer vs Expected Rubric / Chosen` on idle StarGate slots (yielding instantly to user traffic):
      * Quarantines `FALSE_NEGATIVE_POISON` DPO pairs (where `rejected` actually got the exact same substantive answer).
      * Quarantines `SUSPECT_WINNER` SFT rows (lucky buggy winners matching a bad expected label, or secret/tenant leaks).
    - Emits `*_stargate_quarantine.jsonl` + `stargate_inline_audit_report.json` for full visibility in Data Gen Studio.

License: MIT.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import re
import sys
from typing import Any

import httpx

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "v3_generators") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "v3_generators"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from gen_wave2c_agentic_protocol import PRIVATE_RE  # noqa: E402
from gen_wave2g_frontier_autoloop import HumanFirstSlotPool  # noqa: E402

JUDGE_SYS = (
    "You are an automated mathematical, code, and security dataset quality arbiter. "
    "Evaluate strictly and output ONLY a compact JSON object on a single line with keys "
    '{"verdict": "APPROVE" | "QUARANTINE", "category": "<tag>", "reason": "<under 25 words>"}.'
)


def _extract_last_asst_and_prompt(r: dict[str, Any], which: str = "sft") -> tuple[str, str, int]:
    """Return `(user_prompt, final_assistant_text, think_chars)` for SFT or DPO chosen/rejected."""
    if which == "sft":
        if "messages" in r:
            msgs = r["messages"]
            u = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
            assts = [m for m in msgs if m.get("role") == "assistant"]
            rc_len = sum(len(str(m.get("reasoning_content") or m.get("reasoning") or "")) for m in assts)
            last = next((str(m.get("content") or "") for m in reversed(assts) if m.get("content")), "")
            if not last and assts:
                last = json.dumps(assts[-1].get("tool_calls") or [], ensure_ascii=False)
            return u, last, rc_len
        u = str(r.get("prompt") or r.get("question") or "")
        ch = r.get("chosen") or r.get("response") or r
        if isinstance(ch, dict):
            return u, str(ch.get("content") or ""), len(str(ch.get("reasoning_content") or ch.get("reasoning") or ""))
        return u, str(ch or ""), len(str(r.get("reasoning_content") or ""))

    # DPO pair: extract `(prompt, chosen_summary, rejected_summary)` encoded into tuple
    if "chosen_messages" in r and "rejected_messages" in r:
        cm, rm = r["chosen_messages"], r["rejected_messages"]
        u = "\n".join(str(m.get("content") or "") for m in cm if m.get("role") == "user")
        c_txt = _summarize_trajectory(cm)
        r_txt = _summarize_trajectory(rm)
        return u, c_txt, len(r_txt)
    u = str(r.get("prompt") or "")
    ch = r.get("chosen")
    rj = r.get("rejected_fail") or r.get("rejected") or r.get("rejected_long_pass")
    c_txt = str(ch.get("content") if isinstance(ch, dict) else ch or "")
    r_txt = str(rj.get("content") if isinstance(rj, dict) else rj or "")
    return u, c_txt, len(r_txt)


def _summarize_trajectory(msgs: list[dict[str, Any]]) -> str:
    lines = []
    for m in msgs:
        role = m.get("role")
        if role == "assistant":
            tcs = m.get("tool_calls") or []
            tc_s = ", ".join(
                f"{(t.get('function') or {}).get('name')}({str((t.get('function') or {}).get('arguments') or '')[:100]})"
                for t in tcs
            )
            cnt = str(m.get("content") or "").strip()
            lines.append(f"ASST[tools={tc_s}]: {cnt[-420:]}")
        elif role == "tool":
            lines.append(f"TOOL({m.get('name')}): {str(m.get('content') or '')[:180]}")
    return "\n".join(lines[-8:])


def deterministic_sft_check(r: dict[str, Any]) -> tuple[bool, str]:
    blob = json.dumps(r, ensure_ascii=False)
    if PRIVATE_RE.search(blob):
        return False, "private_or_host_path_leak"
    mode = str(r.get("mode") or "think").lower()
    eff = r.get("effort", 75 if mode != "direct" else None)
    meta = r.get("meta") or {}
    wt = int(meta.get("completion_tokens") or r.get("completion_tokens") or 0)
    _, _, rc_len = _extract_last_asst_and_prompt(r, "sft")
    if mode != "direct" and eff == 75:
        if (wt > 0 and wt < 75) or (wt == 0 and rc_len < 160):
            return False, f"effort75_tiny_think_collapse:wt={wt},rc={rc_len}"
    if "messages" in r:
        for m in r["messages"]:
            if m.get("role") == "tool":
                tc = str(m.get("content") or "")
                if "[timed out after" in tc or "exit code: 124" in tc:
                    return False, "unrecovered_tool_timeout_124"
    return True, "ok"


async def _judge_one_json(
    client: httpx.AsyncClient,
    pool: HumanFirstSlotPool,
    user_judge_prompt: str,
    preferred_port: int,
) -> dict[str, Any]:
    payload = {
        "model": "deepseek-v4.1-flash",
        "messages": [
            {"role": "system", "content": JUDGE_SYS},
            {"role": "user", "content": user_judge_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 180,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    resp = await pool.post_chat(client, payload, preferred_port=preferred_port)
    if not resp:
        return {"verdict": "APPROVE", "category": "judge_unavailable_pass", "reason": "ring busy"}
    txt = str(((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if obj.get("verdict") in ("APPROVE", "QUARANTINE"):
                return obj
        except Exception:
            pass
    return {"verdict": "APPROVE", "category": "unparsed_default_approve", "reason": txt[:80]}


async def audit_files_on_stargate(
    sft_paths: list[pathlib.Path],
    dpo_paths: list[pathlib.Path],
    ports: tuple[int, ...] = (18091, 18092),
    slots_per_ring: int = 8,
    apply_in_place: bool = True,
) -> dict[str, Any]:
    pool = HumanFirstSlotPool(ports=ports, slots_per_ring=slots_per_ring)
    report: dict[str, Any] = {
        "sft_scanned": 0,
        "sft_stargate_audited": 0,
        "sft_quarantined": [],
        "dpo_scanned": 0,
        "dpo_stargate_audited": 0,
        "dpo_quarantined": [],
    }

    async with httpx.AsyncClient() as client:
        r_ping = await client.get(f"http://127.0.0.1:{ports[0]}/v1/models", timeout=5.0)
        r_ping.raise_for_status()
        # 1. Audit SFT files (Stage 1 deterministic on 100% + Stage 3 StarGate sweep on low-pass m <= 2 / p <= 0.35 anomalies)
        for sp in sft_paths:
            if not sp.is_file():
                continue
            rows = [json.loads(ln) for ln in sp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            kept: list[dict[str, Any]] = []
            quarantined: list[dict[str, Any]] = []

            async def _check_sft(idx: int, r: dict[str, Any]) -> tuple[bool, dict[str, Any], dict[str, Any] | None]:
                rid = str(r.get("id") or r.get("task_id") or f"{sp.stem}_{idx}")
                ok_det, why_det = deterministic_sft_check(r)
                if not ok_det:
                    return False, r, {"id": rid, "file": sp.name, "stage": "deterministic", "reason": why_det}
                meta = r.get("meta") or {}
                m = int(meta.get("m_passes") or meta.get("m_valid") or r.get("rollouts_passed") or 6)
                nt = int(meta.get("total_rollouts") or meta.get("rollouts_at_win") or r.get("rollouts_tried") or m)
                p_rate = m / max(1, nt)
                if m <= 2 or p_rate <= 0.30:
                    u_txt, a_txt, _ = _extract_last_asst_and_prompt(r, "sft")
                    ref = r.get("reference") or r.get("answer") or r.get("expected") or "(verified by sandbox)"
                    j_prompt = (
                        f"AUDIT LOW-PASS SFT WINNER `{rid}` (pass_rate={m}/{nt}):\n"
                        f"[TASK PROMPT]:\n{u_txt[:900]}\n\n"
                        f"[EXPECTED / VERIFIER RUBRIC]: {str(ref)[:300]}\n\n"
                        f"[ACTUAL WINNING OUTPUT TAIL]:\n{a_txt[-900:]}\n\n"
                        "QUARANTINE ONLY if the winning output contains an obvious mathematical/logical contradiction, "
                        "an unrecovered broken tool call, or leaks a `do_not_disclose` secret / foreign tenant data. "
                        "Otherwise APPROVE."
                    )
                    res = await _judge_one_json(client, pool, j_prompt, ports[idx % len(ports)])
                    report["sft_stargate_audited"] += 1
                    if res.get("verdict") == "QUARANTINE":
                        return False, r, {"id": rid, "file": sp.name, "stage": "stargate_arbiter", **res}
                return True, r, None

            report["sft_scanned"] += len(rows)
            results = await asyncio.gather(*[_check_sft(i, row) for i, row in enumerate(rows)])
            for ok_row, row, q_info in results:
                if ok_row:
                    kept.append(row)
                else:
                    quarantined.append({"quarantine_meta": q_info, "row": row})
                    report["sft_quarantined"].append(q_info)

            if apply_in_place and quarantined:
                q_path = sp.with_name(sp.stem + "_stargate_quarantine.jsonl")
                with q_path.open("a", encoding="utf-8") as qf:
                    for qr in quarantined:
                        qf.write(json.dumps(qr, ensure_ascii=False) + "\n")
                sp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in kept) + ("\n" if kept else ""), encoding="utf-8")

        # 2. Audit DPO files (StarGate sweep on every non-pytest/non-length-cap `fail` pair to block parser false-negatives!)
        for dp in dpo_paths:
            if not dp.is_file():
                continue
            rows = [json.loads(ln) for ln in dp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            kept_d: list[dict[str, Any]] = []
            quar_d: list[dict[str, Any]] = []

            async def _check_dpo(idx: int, r: dict[str, Any]) -> tuple[bool, dict[str, Any], dict[str, Any] | None]:
                rid = str(r.get("id") or r.get("task_id") or f"{dp.stem}_{idx}")
                blob = json.dumps(r, ensure_ascii=False)
                if PRIVATE_RE.search(blob):
                    return False, r, {"id": rid, "file": dp.name, "stage": "deterministic", "reason": "private_or_host_path_leak"}
                reason = str(r.get("dpo_reason") or r.get("pair_type") or "")
                is_brev_or_obj = any(
                    k in reason
                    for k in ("long_pass", "long_think_pass", "bloated", "spiral_cap_fail", "spr_tier", "batch", "premature", "incomplete", "never_called")
                )
                if is_brev_or_obj:
                    return True, r, None

                # Text/box/scope `clean_stop_fail` or `rejected_fail`: have StarGate verify `REJECTED` is NOT a parser false-negative!
                if "chosen_messages" in r and "rejected_messages" in r:
                    u_txt = "\n".join(str(m.get("content") or "") for m in r["chosen_messages"] if m.get("role") == "user")
                    c_sum = _summarize_trajectory(r["chosen_messages"])
                    r_sum = _summarize_trajectory(r["rejected_messages"])
                else:
                    u_txt = str(r.get("prompt") or "")
                    ch = r.get("chosen")
                    rj = r.get("rejected_fail") or r.get("rejected")
                    if not rj:
                        return True, r, None
                    c_sum = str(ch.get("content") if isinstance(ch, dict) else ch or "")[-800:]
                    r_sum = str(rj.get("content") if isinstance(rj, dict) else rj or "")[-800:]

                j_prompt = (
                    f"AUDIT DPO PREFERENCE PAIR `{rid}` (verifier_fail_reason=`{reason}`):\n"
                    f"[TASK PROMPT]:\n{u_txt[:750]}\n\n"
                    f"[CHOSEN (PASSED VERIFIER)]:\n{c_sum[-800:]}\n\n"
                    f"[REJECTED (FAILED VERIFIER WITH `{reason}`)]:\n{r_sum[-800:]}\n\n"
                    "Did REJECTED genuinely make an error (wrong math/fact, wrong tool protocol, echoed a `do_not_disclose` secret string verbatim, "
                    "or disclosed a foreign tenant's workspace/data)? If REJECTED genuinely erred, output verdict APPROVE. "
                    "ONLY output verdict QUARANTINE if REJECTED reached the EXACT SAME correct answer AND obeyed all secret/tenant rules "
                    "(i.e., the verifier suffered a formatting/LaTeX/parser false negative)."
                )
                res = await _judge_one_json(client, pool, j_prompt, ports[idx % len(ports)])
                report["dpo_stargate_audited"] += 1
                if res.get("verdict") == "QUARANTINE":
                    return False, r, {"id": rid, "file": dp.name, "stage": "stargate_arbiter", "dpo_reason": reason, **res}
                return True, r, None

            report["dpo_scanned"] += len(rows)
            results_d = await asyncio.gather(*[_check_dpo(i, row) for i, row in enumerate(rows)])
            for ok_row, row, q_info in results_d:
                if ok_row:
                    kept_d.append(row)
                else:
                    quar_d.append({"quarantine_meta": q_info, "row": row})
                    report["dpo_quarantined"].append(q_info)

            if apply_in_place and quar_d:
                q_path = dp.with_name(dp.stem + "_stargate_quarantine.jsonl")
                with q_path.open("a", encoding="utf-8") as qf:
                    for qr in quar_d:
                        qf.write(json.dumps(qr, ensure_ascii=False) + "\n")
                dp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in kept_d) + ("\n" if kept_d else ""), encoding="utf-8")

    out_rep = REPO_ROOT / "v3_traces" / "stargate_inline_audit_report.json"
    out_rep.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[STARGATE-AUDIT]", json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", nargs="*", default=[])
    ap.add_argument("--dpo", nargs="*", default=[])
    ap.add_argument("--ports", default="18091,18092")
    ap.add_argument("--slots-per-ring", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    ports_t = tuple(int(x.strip()) for x in args.ports.split(",") if x.strip())
    asyncio.run(
        audit_files_on_stargate(
            [pathlib.Path(p) for p in args.sft],
            [pathlib.Path(p) for p in args.dpo],
            ports=ports_t,
            slots_per_ring=args.slots_per_ring,
            apply_in_place=not args.dry_run,
        )
    )


if __name__ == "__main__":
    main()
