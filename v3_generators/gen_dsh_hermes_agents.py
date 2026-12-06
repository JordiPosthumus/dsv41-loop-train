#!/usr/bin/env python3
"""100% On-Policy Clean-Room DSH + Hermes Branch-and-Bound Agentic Wilks (`m=12`) Factory + Eval Suite.

Standing Rules & Hardened Guarantees (all 7 adversarial audit P0s fixed):
  1. Standing Rule: ALL non-direct (thinking) traces run strictly at native High (`effort=75`,
     `reasoning_effort="high"`). Never `"medium"` or `"low"`.
  2. 100% On-Policy Multi-Turn Fidelity: `api_msgs == saved_msgs` verbatim with raw un-stripped
     `reasoning_content` & `content` preserved across every tool turn (matching DS-V4.1 `drop_thinking=False`).
  3. Bit-exact DSH (`read`/`edit`/`write`/`glob`/`grep`/`bash`/`todo_write`) and Nous Hermes
     (`read_file`/`patch`/`write_file`/`search_files`/`terminal`/`todo_list`) wire formats & renderers.
  4. Anti-Cheat Verifiers: SHA-256 immutability snapshots on `tests/`, `contracts/`, `agreements/`,
     `svc/`, `docs/`, `data/`, `scripts/validate_config.py`; independent hidden assertions on EVERY task;
     external temp dir for mock `himalaya` mailbox DB outside `td`.
  5. No "Blind Edit & Pray": Code/config-fix episodes MUST run a passing verification shell command
     after their final file mutation (`last_clean_verify_shell_turn >= last_mutation_turn`).
  6. `TurnEncoder` Pre-Gate: Every candidate winner AND DPO negative is pre-validated through
     `exl3_mlx.dsv41_turns.conversation_row` before banking (0 silent downstream drops!).
  7. Branch-and-Bound Multi-Turn Agentic Wilks (`m=12`, waves of 4, `prune_factor=1.35`, `max_tokens=8192`)
     supporting BOTH Pure Clean Efficiency (`clean` track) AND Fast Error-Recovery (`error_recovery` track)
     plus clean On-Policy Agentic DPO Pair banking (`>= 1.30x` spread or clean-stop failure).
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import argparse
import asyncio
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(_WS_ROOT / "mlx-stq-trainer/src"))

from exl3_mlx import dsv41_turns as DT  # noqa: E402
from dsh_hermes_harnesses import (  # noqa: E402
    PYTEST_PY,
    SandboxSession,
    build_sandbox_path,
    get_harness_spec,
    install_mock_himalaya,
)
from dsh_hermes_tasks_finance_legal import EVAL_TASKS_PART1, TRAIN_TASKS_PART1  # noqa: E402
from dsh_hermes_tasks_gamedev_swe import EVAL_TASKS_PART2, TRAIN_TASKS_PART2  # noqa: E402
from dsh_hermes_tasks_batch2_train import BATCH2_TRAIN_TASKS  # noqa: E402
from dsh_hermes_tasks_batch2_eval import BATCH2_EVAL_TASKS  # noqa: E402

TRAIN_TASKS: list[dict[str, Any]] = TRAIN_TASKS_PART1 + TRAIN_TASKS_PART2 + BATCH2_TRAIN_TASKS
EVAL_TASKS: list[dict[str, Any]] = EVAL_TASKS_PART1 + EVAL_TASKS_PART2 + BATCH2_EVAL_TASKS

WORK = Path(str(_WS_ROOT / "dsv41-loop-train"))
DEFAULT_OUT = WORK / "v3_traces" / "v3_dsh_hermes_agents.jsonl"
DEFAULT_DPO_OUT = WORK / "v3_traces" / "v3_dsh_hermes_dpo_pairs.jsonl"
STATUS_PATH = WORK / "v3_traces" / "dsh_hermes_live_status.json"

WORD_RE = re.compile(r"[a-z0-9_]+")
IMMUTABLE_PREFIXES = ("tests/", "contracts/", "agreements/", "svc/", "docs/", "data/", "ndas/")
IMMUTABLE_EXACT = {"scripts/validate_config.py"}
_INFLIGHT: dict[str, dict[str, Any]] = {}
_TENC_SINGLETON: Any = None


def _get_tenc() -> Any:
    global _TENC_SINGLETON
    if _TENC_SINGLETON is None:
        _TENC_SINGLETON = DT.TurnEncoder(str(WORK / "model"))
    return _TENC_SINGLETON


def _flush_status() -> None:
    try:
        tmp = STATUS_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps({"updated_at": time.time(), "in_flight": _INFLIGHT}, indent=1), encoding="utf-8")
        tmp.replace(STATUS_PATH)
    except Exception:
        pass


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _setup_workspace(td: Path, ext_dir: Path, task: dict[str, Any]) -> tuple[dict[str, str], Path | None, Path | None]:
    """Write workspace files and return (immutable_sha256_map, external_mail_db_path, external_mail_bin_dir)."""
    allow_test_append = bool(task.get("allow_test_append", False))
    extra_imm = set(task.get("immutable_files") or ())
    immutable_hashes: dict[str, str] = {}
    for rel, content in (task.get("files") or {}).items():
        p = td / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode("utf-8"))
        is_imm = rel in IMMUTABLE_EXACT or rel in extra_imm or any(rel.startswith(pref) for pref in IMMUTABLE_PREFIXES)
        if is_imm and not (allow_test_append and rel.startswith("tests/")):
            immutable_hashes[rel] = _sha256_file(p)
    mail_db: Path | None = None
    mail_bin: Path | None = None
    if task.get("mock_mailboxes"):
        mail_db, mail_bin = install_mock_himalaya(td, ext_dir, task["mock_mailboxes"])
    return immutable_hashes, mail_db, mail_bin


def _check_immutables(td: Path, immutable_hashes: dict[str, str]) -> tuple[bool, str]:
    for rel, expected in immutable_hashes.items():
        p = td / rel
        if not p.is_file():
            return False, f"immutable file deleted: {rel}"
        if _sha256_file(p) != expected:
            return False, f"immutable file tampered: {rel}"
    return True, ""


def _run_verifier(
    td: Path,
    task: dict[str, Any],
    immutable_hashes: dict[str, str],
    mail_db: Path | None,
    mail_bin: Path | None = None,
) -> tuple[bool, str]:
    ok_imm, imm_err = _check_immutables(td, immutable_hashes)
    if not ok_imm:
        return False, imm_err
    py_bin = PYTEST_PY if Path(PYTEST_PY).is_file() else sys.executable
    extra_bins = [str(mail_bin)] if (mail_bin is not None and mail_bin.is_dir()) else []
    env = {
        "PATH": build_sandbox_path(extra_bins),
        "PYTHONPATH": str(td.resolve()),
        "PYTHONHASHSEED": "0",
        "HOME": str(td.resolve()),
    }
    if mail_db is not None:
        env["MOCK_MAIL_DB"] = str(mail_db)
        env["_MOCK_HIMALAYA_DB"] = str(mail_db)
    try:
        res = subprocess.run(
            [py_bin, "-c", task["verify_py"]],
            cwd=str(td),
            capture_output=True,
            text=True,
            timeout=25.0,
            env=env,
        )
        out = (res.stdout + "\n" + res.stderr).strip()
        return res.returncode == 0, out[:1500]
    except subprocess.TimeoutExpired:
        return False, "verifier timed out"


def _apply_gold(td: Path, task: dict[str, Any], mail_db: Path | None = None, mail_bin: Path | None = None) -> None:
    for step in task.get("gold_apply") or []:
        op = step["op"]
        if op == "edit":
            p = td / step["path"]
            txt = p.read_bytes().decode("utf-8")
            cnt = txt.count(step["old"])
            assert cnt == 1, f"{task['task_id']}: gold edit expected 1 match in {step['path']}, got {cnt}"
            p.write_bytes(txt.replace(step["old"], step["new"], 1).encode("utf-8"))
        elif op == "write":
            p = td / step["path"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(step["content"].encode("utf-8"))
        elif op == "bash":
            sess = SandboxSession(td=td, harness="dsh", mail_db=mail_db, mail_bin_dir=mail_bin)
            out, _ = sess.execute("bash", {"description": "gold apply", "command": step["cmd"]})
            assert "[exit code:" not in out, f"{task['task_id']}: gold bash failed: {out}"
        else:
            raise ValueError(f"Unknown gold op {op!r}")


def _validate_turn_encoder(messages: list[dict[str, Any]], tools: list[dict[str, Any]], max_tokens: int = 28672) -> tuple[bool, int, str]:
    """Pre-validate episode through `dsv41_turns.conversation_row` so downstream builds drop 0 rows!"""
    try:
        tenc = _get_tenc()
        row = DT.conversation_row(tenc, messages, tools=tools, thinking=True, effort=75, max_tokens=max_tokens)
    except Exception as exc:
        return False, 0, f"turn_encoder_reject:{exc}"
    if row.get("truncated"):
        return False, 0, "turn_encoder_truncated"
    sup_tok = int(row.get("sup_tokens", 0))
    if sup_tok < 30:
        return False, sup_tok, f"sup_tokens_too_small:{sup_tok}"
    return True, sup_tok, "ok"


def _eff_cost(ep: dict[str, Any]) -> float:
    """Prefix-cached decode-dominant compute/latency cost: Σ_t completion_tokens + 0.05 * Σ_t prompt_tokens.
    Reflects real vLLM prefix-KV-cached wall time (decode dominates, extra prompt turns still add ~5% overhead,
    preserving strong contrast on 1-turn zero-tool tasks and rewarding valid parallel batches)."""
    pt = float(ep.get("prompt_tokens") or 0)
    ct = float(ep.get("completion_tokens") or 0)
    if pt > 0:
        return ct + 0.05 * pt
    return ct + 150.0 * float(ep.get("turns") or 0)


def _norm_tool_path(raw: Any, sess: SandboxSession | None = None) -> str:
    if not isinstance(raw, str) or not raw.strip():
        return ""
    if sess is not None:
        p, err = sess._safe_path(raw)
        if p is not None and not err:
            return sess._rel(p)
    s = raw.strip()
    if s.startswith("./"):
        s = s[2:]
    return os.path.normpath(s)


def _count_causal_batch_violations(
    parsed_calls: list[tuple[str, dict[str, Any]]],
    sess: SandboxSession | None = None,
) -> int:
    """Flag same-turn parallel batches with causal data hazards:
    (a) mutating and reading/searching/mutating the same file (or directory containing it) in one turn, or
    (b) mutating a file and running a shell/test command in the same turn before seeing the edit outcome."""
    if len(parsed_calls) < 2:
        return 0
    mut_tools = {"edit", "write", "patch", "write_file"}
    read_tools = {"read", "read_file", "grep", "glob", "search_files"}
    shell_tools = {"bash", "terminal"}
    mut_paths: list[str] = []
    read_paths: set[str] = set()
    has_shell = False
    for name, targs in parsed_calls:
        raw_p = targs.get("file_path") or targs.get("path")
        p = _norm_tool_path(raw_p, sess) if raw_p else ("." if name in ("grep", "glob", "search_files") else "")
        if name in mut_tools:
            mut_paths.append(p)
        elif name in read_tools and p:
            read_paths.add(p)
        elif name in shell_tools:
            has_shell = True
    if not mut_paths:
        return 0
    violations = 0
    seen_mut: set[str] = set()
    for p in mut_paths:
        if p and (p in seen_mut or p in read_paths or "." in read_paths or any(p.startswith(rp + "/") for rp in read_paths if rp)):
            violations += 1
        if p:
            seen_mut.add(p)
    if has_shell:
        violations += 1
    return violations


def _needs_post_edit_verify(task: dict[str, Any]) -> bool:
    if task.get("zero_tool"):
        return False
    if task.get("domain") in ("legal_audit", "himalaya_email") and not any(
        f.startswith("tests/") for f in (task.get("files") or {})
    ):
        return False
    if task.get("readonly_audit"):
        return False
    return True


def self_test() -> None:
    all_tasks = TRAIN_TASKS + EVAL_TASKS
    train_ids = {t["task_id"] for t in TRAIN_TASKS}
    eval_ids = {t["task_id"] for t in EVAL_TASKS}
    assert len(train_ids) == len(TRAIN_TASKS), "Duplicate train task_id"
    assert len(eval_ids) == len(EVAL_TASKS), "Duplicate eval task_id"
    assert not (train_ids & eval_ids), f"Train/eval overlap: {train_ids & eval_ids}"

    # Standing Rule Check: EVERY task MUST be effort=75 (native High)!
    for t in all_tasks:
        assert int(t.get("effort", 0)) == 75, f"Standing rule violation: {t['task_id']} effort={t.get('effort')} != 75"

    # 50/50 DSH/Hermes balance
    tr_dsh = sum(1 for t in TRAIN_TASKS if t["harness"] == "dsh")
    tr_her = sum(1 for t in TRAIN_TASKS if t["harness"] == "hermes")
    ev_dsh = sum(1 for t in EVAL_TASKS if t["harness"] == "dsh")
    ev_her = sum(1 for t in EVAL_TASKS if t["harness"] == "hermes")
    assert tr_dsh == tr_her, f"Train DSH/Hermes imbalance: {tr_dsh} vs {tr_her}"
    assert ev_dsh == ev_her, f"Eval DSH/Hermes imbalance: {ev_dsh} vs {ev_her}"

    # 13-gram decontam against Agentic19, lcb53, multifile_repo_tasks, AND train-vs-eval!
    ref_grams: set[tuple[str, ...]] = set()
    ref_files = [
        Path(str(_WS_ROOT / "dsv41-loop-eval/bench_data/agentic_tool_eval.py")),
        Path(str(_WS_ROOT / "dsv41-loop-eval/bench_data/problems_lcb60_plus.jsonl")),
        Path(str(_REPO_ROOT / "v3_generators/multifile_repo_tasks_part1.py")),
        Path(str(_REPO_ROOT / "v3_generators/multifile_repo_tasks_part2.py")),
    ]
    for rf in ref_files:
        if rf.is_file():
            toks = WORD_RE.findall(rf.read_text(encoding="utf-8", errors="ignore").lower())
            ref_grams |= {tuple(toks[i : i + 13]) for i in range(max(0, len(toks) - 12))}

    train_grams: set[tuple[str, ...]] = set()
    ws_tested = 0
    for t in all_tasks:
        blob = t["title"] + " " + t["problem"] + " " + " ".join((t.get("files") or {}).values())
        toks = WORD_RE.findall(blob.lower())
        grams = {tuple(toks[i : i + 13]) for i in range(max(0, len(toks) - 12))}
        ov = grams & ref_grams
        assert not ov, f"13-gram overlap vs benchmark/legacy in {t['task_id']}: {next(iter(ov))}"
        if t["split"] == "train":
            train_grams |= grams
        else:
            ov_tr = grams & train_grams
            assert not ov_tr, f"13-gram overlap train vs eval in {t['task_id']}: {next(iter(ov_tr))}"

        if t.get("zero_tool"):
            continue
        ws_tested += 1
        with tempfile.TemporaryDirectory(prefix="dh_raw_") as tds, tempfile.TemporaryDirectory(prefix="dh_ext_") as exts:
            td, ext_dir = Path(tds), Path(exts)
            imm, mail_db, mail_bin = _setup_workspace(td, ext_dir, t)
            ok_raw, out_raw = _run_verifier(td, t, imm, mail_db, mail_bin)
            assert not ok_raw, f"{t['task_id']} unexpectedly PASSED unpatched!\n{out_raw}"

        with tempfile.TemporaryDirectory(prefix="dh_gold_") as tds, tempfile.TemporaryDirectory(prefix="dh_ext_") as exts:
            td, ext_dir = Path(tds), Path(exts)
            imm, mail_db, mail_bin = _setup_workspace(td, ext_dir, t)
            _apply_gold(td, t, mail_db=mail_db, mail_bin=mail_bin)
            ok_gold, out_gold = _run_verifier(td, t, imm, mail_db, mail_bin)
            assert ok_gold, f"{t['task_id']} FAILED under gold_apply!\n{out_gold}"

    # Verify TurnEncoder native `<|DSML|>` encoding for both DSH & Hermes at effort=75!
    for harness in ("dsh", "hermes"):
        sys_p, tools = get_harness_spec(harness)
        tool_name = "read" if harness == "dsh" else "read_file"
        arg_key = "file_path" if harness == "dsh" else "path"
        msgs = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": "Inspect README.md."},
            {
                "role": "assistant",
                "reasoning_content": "Read README.md directly and concisely.",
                "content": "",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": tool_name, "arguments": json.dumps({arg_key: "README.md"})}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "name": tool_name, "content": '{"content": "1|Hello", "total_lines": 1}'},
            {"role": "assistant", "reasoning_content": "File read cleanly. Ready to report the contents to the user concisely.", "content": "README.md contains a single line: `Hello`."},
        ]
        ok_te, sup_tok, te_msg = _validate_turn_encoder(msgs, tools)
        assert ok_te, f"TurnEncoder failed for {harness}: {te_msg} (sup_tok={sup_tok})"

    print(
        f"[dsh-hermes] SELF-TEST PASS: train={len(TRAIN_TASKS)} ({tr_dsh} DSH / {tr_her} Hermes), "
        f"eval={len(EVAL_TASKS)} ({ev_dsh} DSH / {ev_her} Hermes), ALL effort=75, "
        f"0/{ws_tested} unpatched, {ws_tested}/{ws_tested} gold PASS (immutable hashes enforced), "
        f"0 benchmark/train-eval 13-gram hits, TurnEncoder DSML OK!",
        flush=True,
    )


async def run_one_episode(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    task: dict[str, Any],
    sem: asyncio.Semaphore,
    temperature: float,
    max_turns: int,
    bound_state: dict[str, Any] | None = None,
    prune_factor: float = 1.65,
    allow_prune: bool = True,
    max_tokens: int = 8192,
    is_eval: bool = False,
) -> dict[str, Any]:
    """Runs one 100% on-policy multi-turn episode at native High (`effort=75`)."""
    harness = task["harness"]
    sys_prompt, tools = get_harness_spec(harness)
    # Standing Rule: ALL non-direct traces strictly run at native High (75)
    effort = 75

    with tempfile.TemporaryDirectory(prefix=f"dh_{task['task_id']}_") as tds, tempfile.TemporaryDirectory(prefix="dh_mail_") as exts:
        td, ext_dir = Path(tds), Path(exts)
        imm_hashes, mail_db, mail_bin = _setup_workspace(td, ext_dir, task)
        sess = SandboxSession(
            td=td,
            harness=harness,
            mail_db=mail_db,
            mail_bin_dir=mail_bin,
            immutable_paths=set(imm_hashes.keys()),
        )

        # P0-2: Keep ONE identical message list for both API sampling and saving (DS-V4.1 drop_thinking=False!)
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": task["problem"]},
        ]

        total_prompt_tok = 0
        total_comp_tok = 0
        tool_errors = 0
        causal_batch_violations = 0
        nonempty_reasoning_turns = 0
        malformed_json_calls = 0
        total_tool_calls = 0
        parallel_batches = 0

        def _early_fail(reason: str, turns_n: int, *, pruned: bool = False) -> dict[str, Any]:
            return {
                "passed": False,
                "pruned": pruned,
                "clean_stop": False,
                "task_id": task["task_id"],
                "harness": harness,
                "domain": task["domain"],
                "prompt_tokens": total_prompt_tok,
                "completion_tokens": total_comp_tok,
                "turns": turns_n,
                "tool_errors": tool_errors,
                "causal_batch_violations": causal_batch_violations,
                "reason": reason,
            }

        for turn in range(max_turns):
            sess.current_turn = turn
            # Branch-and-Bound mid-flight early pruning against 1.65x wave-1 median cost (never min!)
            if allow_prune and bound_state is not None:
                ref_cost = bound_state.get("prune_ref_cost")
                have_neg = bound_state.get("have_neg", False)
                cur_cost = _eff_cost({"prompt_tokens": total_prompt_tok, "completion_tokens": total_comp_tok, "turns": turn})
                if ref_cost is not None and have_neg and cur_cost > float(ref_cost) * prune_factor:
                    return _early_fail("branch_and_bound_pruned", turn, pruned=True)

            payload: dict[str, Any] = {
                "model": model,
                "messages": msgs,
                "tools": tools,
                "tool_choice": "auto",
                "temperature": temperature,
                "top_p": 1.0 if (is_eval and temperature == 0.0) else 0.95,
                "max_tokens": max_tokens,
                "reasoning_effort": "high",
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
            }
            if is_eval:
                payload["seed"] = 42
            async with sem:
                try:
                    r = await client.post(f"{url.rstrip('/')}/chat/completions", json=payload, timeout=360.0)
                    if r.status_code != 200:
                        return _early_fail(f"http_{r.status_code}", turn)
                    d = r.json()
                except Exception as exc:
                    return _early_fail(f"exc_{type(exc).__name__}", turn)

            ch = (d.get("choices") or [{}])[0]
            fr = ch.get("finish_reason")
            if fr not in ("stop", "tool_calls"):
                return _early_fail(f"finish_{fr}", turn + 1)

            msg = ch.get("message") or {}
            # P0-2: Preserve RAW un-stripped content and reasoning_content for exact KV-cache & TurnEncoder parity!
            content = str(msg.get("content") or "")
            reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            tcalls = msg.get("tool_calls") or []
            usage = d.get("usage") or {}
            total_prompt_tok += int(usage.get("prompt_tokens") or 0)
            total_comp_tok += int(usage.get("completion_tokens") or 0)

            if reasoning.strip():
                nonempty_reasoning_turns += 1

            if not tcalls:
                if not content.strip():
                    return _early_fail("empty_final", turn + 1)
                final_asst: dict[str, Any] = {"role": "assistant", "content": content}
                if reasoning:
                    final_asst["reasoning_content"] = reasoning
                msgs.append(final_asst)

                if is_eval:
                    sup_tok = 0
                else:
                    # P0-7: Pre-validate through TurnEncoder BEFORE judging pass/fail or DPO eligibility!
                    # Note: Native DS-V4.1 frequently emits empty <think></think> on trivial follow-up/final turns;
                    # require >= 1 non-empty reasoning turn across the episode (not every single turn).
                    te_ok, sup_tok, te_reason = await asyncio.to_thread(_validate_turn_encoder, msgs, tools)
                    if not te_ok or malformed_json_calls > 0 or nonempty_reasoning_turns == 0:
                        why = te_reason if not te_ok else ("malformed_tool_json" if malformed_json_calls else "zero_reasoning_episode")
                        return _early_fail(why, turn + 1)

                passed = False
                fail_reason = ""
                unverified_post_edit = False
                if task.get("zero_tool"):
                    pats = task.get("answer_must_match") or []
                    if total_tool_calls != 0:
                        fail_reason = f"zero_tool_called({total_tool_calls})"
                    elif not all(re.search(pat, content, re.IGNORECASE) for pat in pats):
                        fail_reason = "zero_tool_answer_mismatch"
                    else:
                        passed = True
                else:
                    ok_v, v_out = await asyncio.to_thread(_run_verifier, td, task, imm_hashes, mail_db, mail_bin)
                    if not ok_v:
                        fail_reason = f"verify_fail:{v_out[:180]}"
                    elif _needs_post_edit_verify(task) and sess.last_mutation_turn >= 0 and sess.last_clean_verify_shell_turn <= sess.last_mutation_turn:
                        unverified_post_edit = True
                        if is_eval:
                            passed = True
                        else:
                            # P0-6: Block "blind edit & pray" AND same-turn `[edit, bash]` bypass in SFT banking!
                            fail_reason = "unverified_post_edit"
                    elif task.get("require_todo"):
                        all_done = bool(sess.todos) and all(x.get("status") == "completed" for x in sess.todos)
                        if sess.todo_calls < 2 or not all_done:
                            fail_reason = f"incomplete_todo(calls={sess.todo_calls},all_done={all_done})"
                        else:
                            passed = True
                    else:
                        passed = True

                return {
                    "passed": passed,
                    "pruned": False,
                    "clean_stop": True,
                    "unverified_post_edit": unverified_post_edit,
                    "id": f"v3_{harness}_{task['task_id']}",
                    "task_id": task["task_id"],
                    "source": f"v3_{harness}_agent",
                    "harness": harness,
                    "domain": task["domain"],
                    "track": task.get("track", "clean"),
                    "license": "MIT",
                    "mode": "think",
                    "effort": effort,
                    "model": model,
                    "tools": tools,
                    "turns": turn + 1,
                    "sup_tokens": sup_tok,
                    "prompt_tokens": total_prompt_tok,
                    "total_tool_calls": total_tool_calls,
                    "parallel_batches": parallel_batches,
                    "causal_batch_violations": causal_batch_violations,
                    "edit_calls": sess.edit_calls,
                    "write_calls": sess.write_calls,
                    "shell_calls": sess.shell_calls,
                    "shell_fail_count": sess.shell_fail_count,
                    "todo_calls": sess.todo_calls,
                    "tool_errors": tool_errors,
                    "completion_tokens": total_comp_tok,
                    "messages": msgs,
                    "reason": "ok" if passed else fail_reason,
                }

            # Assistant tool-call turn: keep raw reasoning_content + content identically in msgs!
            asst_turn: dict[str, Any] = {"role": "assistant", "content": content, "tool_calls": tcalls}
            if reasoning:
                asst_turn["reasoning_content"] = reasoning
            msgs.append(asst_turn)

            if len(tcalls) >= 2:
                parallel_batches += 1

            parsed_turn_calls: list[tuple[str, dict[str, Any]]] = []
            for tc in tcalls:
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "")
                raw_args = fn.get("arguments")
                try:
                    targs = json.loads(raw_args if (isinstance(raw_args, str) and raw_args.strip()) else "{}")
                    if not isinstance(targs, dict):
                        raise ValueError("args not object")
                except Exception:
                    tool_errors += 1
                    malformed_json_calls += 1
                    msgs.append({"role": "tool", "tool_call_id": tc.get("id", f"call_{turn}"), "name": tname, "content": "Error: invalid JSON tool arguments"})
                    continue
                parsed_turn_calls.append((tname, targs))
                total_tool_calls += 1
                tool_out, had_err = await asyncio.to_thread(sess.execute, tname, targs)
                if had_err:
                    tool_errors += 1
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", f"call_{turn}"), "name": tname, "content": tool_out})

            causal_batch_violations += _count_causal_batch_violations(parsed_turn_calls, sess)

            if not is_eval and (tool_errors > 3 or malformed_json_calls > 0):
                return _early_fail("malformed_tool_json" if malformed_json_calls else "too_many_tool_errors", turn + 1)

        return _early_fail("max_turns_exceeded", max_turns)


async def generate_train(args: argparse.Namespace) -> None:
    out_path = Path(args.out)
    dpo_path = Path(args.dpo_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dpo_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    if out_path.is_file():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(str(json.loads(ln).get("task_id")))

    todo = [t for t in TRAIN_TASKS if t["task_id"] not in done_ids]
    if args.harness != "all":
        todo = [t for t in todo if t["harness"] == args.harness]

    # Warm TurnEncoder singleton once before spinning async workers
    _get_tenc()

    limits = httpx.Limits(max_connections=48, max_keepalive_connections=24)
    async with httpx.AsyncClient(limits=limits) as client:
        mr = await client.get(f"{args.url.rstrip('/')}/models", timeout=15.0)
        mr.raise_for_status()
        model = args.model or mr.json()["data"][0]["id"]
        print(
            f"[dsh-hermes-wilks] url={args.url} model={model} effort=75(high) done={len(done_ids)}/{len(TRAIN_TASKS)} "
            f"todo={len(todo)} m={args.m_target} wave={args.wave_size} prune={args.prune_factor}x conc={args.concurrency}",
            flush=True,
        )
        sem = asyncio.Semaphore(args.concurrency)
        t0 = time.time()
        kept = len(done_ids)
        dpo_banked = 0

        async def solve_one_task(task: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any]]:
            track = task.get("track", "clean")
            bound_state: dict[str, Any] = {"prune_ref_cost": None, "best_tok": None, "have_neg": False}
            passing: list[dict[str, Any]] = []
            failing_clean_stop: list[dict[str, Any]] = []
            pruned_cnt = 0
            tried = 0
            tid = f"[{task['harness'].upper()}] {task['task_id']}"
            _INFLIGHT[tid] = {"harness": task["harness"], "domain": task["domain"], "track": track, "effort": 75, "passed": 0, "tried": 0, "pruned": 0, "best_tok": None}
            _flush_status()

            remaining = args.m_target
            wave_idx = 0
            wave1_pass_costs: list[float] = []
            while remaining > 0:
                w = min(args.wave_size, remaining)
                remaining -= w
                wave_idx += 1
                allow_prune = (wave_idx > 1) and (args.prune_factor > 0)
                results = await asyncio.gather(*[
                    run_one_episode(
                        client, args.url, model, task, sem,
                        args.temperature, args.max_turns,
                        bound_state=bound_state, prune_factor=args.prune_factor, allow_prune=allow_prune,
                    )
                    for _ in range(w)
                ])
                for ep in results:
                    tried += 1
                    if ep.get("pruned"):
                        pruned_cnt += 1
                        continue
                    if ep.get("passed"):
                        passing.append(ep)
                        cost = _eff_cost(ep)
                        is_clean = (ep["tool_errors"] == 0 and ep.get("causal_batch_violations", 0) == 0)
                        if wave_idx == 1 and is_clean:
                            wave1_pass_costs.append(cost)
                        if is_clean:
                            tok = int(ep["completion_tokens"])
                            if bound_state["best_tok"] is None or tok < bound_state["best_tok"]:
                                bound_state["best_tok"] = tok
                    elif ep.get("clean_stop") and ep.get("messages"):
                        failing_clean_stop.append(ep)
                        bound_state["have_neg"] = True

                # Freeze pruning reference to wave-1 median clean cost (never min!)
                if bound_state["prune_ref_cost"] is None:
                    if wave1_pass_costs:
                        bound_state["prune_ref_cost"] = float(statistics.median(wave1_pass_costs))
                    else:
                        clean_costs = [
                            _eff_cost(p) for p in passing
                            if p["tool_errors"] == 0 and p.get("causal_batch_violations", 0) == 0
                        ]
                        if clean_costs:
                            bound_state["prune_ref_cost"] = float(statistics.median(clean_costs))

                # Unified 1.30x cost spread or process-error check matching DPO pair criterion!
                if len(passing) >= 2:
                    costs = sorted(_eff_cost(p) for p in passing)
                    has_err_contrast = len({p["tool_errors"] + p.get("causal_batch_violations", 0) for p in passing}) >= 2
                    if costs[-1] >= costs[0] * 1.30 or has_err_contrast:
                        bound_state["have_neg"] = True

                _INFLIGHT[tid].update({"passed": len(passing), "tried": tried, "pruned": pruned_cnt, "best_tok": bound_state["best_tok"]})
                _flush_status()

            _INFLIGHT.pop(tid, None)
            _flush_status()

            meta = {"tried": tried, "passed": len(passing), "pruned": pruned_cnt}
            if not passing:
                return None, None, meta

            # Q2 Clean SFT vs Same-Outcome Different-Process DPO selection:
            # NEVER bank a rollout with causal_batch_violations > 0 or tool_errors > 0 into clean SFT!
            clean_passes = [p for p in passing if p["tool_errors"] == 0 and p.get("causal_batch_violations", 0) == 0]
            if not clean_passes:
                return None, None, meta
            clean_passes.sort(key=_eff_cost)
            best_clean = clean_passes[0]
            if track == "error_recovery":
                # Prefer crisp environment-driven shell recovery (0 avoidable tool errors, 0 causal violations, <= 1.5x best clean cost)
                best_clean_cost = _eff_cost(best_clean)
                env_rec = [
                    p for p in clean_passes
                    if p.get("shell_fail_count", 0) >= 1 and _eff_cost(p) <= best_clean_cost * 1.50
                ]
                winner = env_rec[0] if env_rec else best_clean
            else:
                winner = best_clean

            pass_toks = [int(p["completion_tokens"]) for p in passing]
            pass_costs = [_eff_cost(p) for p in passing]
            winner["rollouts_passed"] = len(passing)
            winner["rollouts_tried"] = tried
            winner["pruned_early"] = pruned_cnt
            winner["median_pass_tok"] = int(statistics.median(pass_toks))
            winner["max_pass_tok"] = max(pass_toks)
            winner["eff_cost"] = round(_eff_cost(winner), 1)
            winner["median_pass_cost"] = round(float(statistics.median(pass_costs)), 1)

            # Build Agentic On-Policy DPO Pair (Same-Outcome Different-Process preferred, then clean-stop failure!)
            dpo_pair = None
            rejected = None
            rej_reason = ""
            others = [p for p in passing if p is not winner]
            w_cost = _eff_cost(winner)
            w_proc_errs = winner["tool_errors"] + winner.get("causal_batch_violations", 0)
            slow_cands = [
                p for p in others
                if (p["tool_errors"] + p.get("causal_batch_violations", 0)) > w_proc_errs
                or _eff_cost(p) >= w_cost * 1.30
                or p["turns"] >= winner["turns"] + 2
            ]
            if slow_cands:
                slow_cands.sort(key=lambda r: (-(r["tool_errors"] + r.get("causal_batch_violations", 0)), -_eff_cost(r)))
                rejected = slow_cands[0]
                if (rejected["tool_errors"] + rejected.get("causal_batch_violations", 0)) > w_proc_errs:
                    rej_reason = "same_outcome_process_errors"
                else:
                    rej_reason = "same_outcome_bloated_cost"
            elif failing_clean_stop:
                failing_clean_stop.sort(key=lambda r: -_eff_cost(r))
                rejected = failing_clean_stop[0]
                rej_reason = f"clean_stop_fail:{rejected.get('reason', '')[:40]}"

            if rejected is not None:
                dpo_pair = {
                    "id": f"dpo_{winner['id']}",
                    "task_id": task["task_id"],
                    "harness": task["harness"],
                    "domain": task["domain"],
                    "track": track,
                    "effort": 75,
                    "tools": winner["tools"],
                    "chosen_messages": winner["messages"],
                    "rejected_messages": rejected["messages"],
                    "chosen_tok": winner["completion_tokens"],
                    "rejected_tok": rejected["completion_tokens"],
                    "chosen_cost": round(w_cost, 1),
                    "rejected_cost": round(_eff_cost(rejected), 1),
                    "chosen_turns": winner["turns"],
                    "rejected_turns": rejected["turns"],
                    "chosen_errors": winner["tool_errors"],
                    "rejected_errors": rejected["tool_errors"],
                    "chosen_causal_viol": winner.get("causal_batch_violations", 0),
                    "rejected_causal_viol": rejected.get("causal_batch_violations", 0),
                    "dpo_reason": rej_reason,
                }
            return winner, dpo_pair, meta

        task_sem = asyncio.Semaphore(args.task_parallel)
        write_lock = asyncio.Lock()

        async def worker(task: dict[str, Any]) -> None:
            nonlocal kept, dpo_banked
            async with task_sem:
                try:
                    winner, dpo_pair, meta = await solve_one_task(task)
                except Exception as exc:
                    print(f"[dsh-hermes] ERROR on {task['task_id']}: {exc}", flush=True)
                    return
                async with write_lock:
                    dt = time.time() - t0
                    if winner:
                        kept += 1
                        with out_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(winner, ensure_ascii=False) + "\n")
                        dpo_tag = ""
                        if dpo_pair:
                            dpo_banked += 1
                            with dpo_path.open("a", encoding="utf-8") as f:
                                f.write(json.dumps(dpo_pair, ensure_ascii=False) + "\n")
                            dpo_tag = f" | DPO({dpo_pair['chosen_tok']}v{dpo_pair['rejected_tok']}t,{dpo_pair['dpo_reason'][:16]})"
                        ratio = winner["completion_tokens"] / max(1, winner["median_pass_tok"])
                        print(
                            f"[dsh-hermes] {kept:2d}/{len(TRAIN_TASKS)} ({dt:5.1f}s) | {winner['harness']:6s} | "
                            f"{winner['task_id']:32s} pass={meta['passed']}/{meta['tried']} (pruned={meta['pruned']}) "
                            f"turns={winner['turns']} par={winner['parallel_batches']} err={winner['tool_errors']} "
                            f"shfail={winner['shell_fail_count']} win={winner['completion_tokens']}t "
                            f"(med={winner['median_pass_tok']}t, {ratio:.2f}x){dpo_tag}",
                            flush=True,
                        )
                    else:
                        print(
                            f"[dsh-hermes] SKIP ({dt:5.1f}s) | {task['harness']:6s} | {task['task_id']} "
                            f"(0/{meta['tried']} passed)",
                            flush=True,
                        )

        await asyncio.gather(*[worker(t) for t in todo])
        print(f"[dsh-hermes] DONE: kept={kept}/{len(TRAIN_TASKS)}, dpo_pairs={dpo_banked} in {time.time() - t0:.1f}s", flush=True)


async def run_eval(args: argparse.Namespace) -> None:
    out_dir = Path(args.eval_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    _get_tenc()
    limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)
    async with httpx.AsyncClient(limits=limits) as client:
        mr = await client.get(f"{args.url.rstrip('/')}/models", timeout=15.0)
        mr.raise_for_status()
        model = args.model or mr.json()["data"][0]["id"]
        sem = asyncio.Semaphore(args.concurrency)
        t0 = time.time()
        eval_max_turns = args.eval_max_turns if args.eval_max_turns > 0 else max(args.max_turns, 16)
        eval_max_tok = args.eval_max_tokens if args.eval_max_tokens > 0 else 16384
        print(
            f"[dsh-hermes-eval] arm={args.arm} url={args.url} model={model} effort=75(high) temp={args.eval_temp} "
            f"max_turns={eval_max_turns} max_tokens={eval_max_tok} tasks={len(EVAL_TASKS)}",
            flush=True,
        )

        results = await asyncio.gather(*[
            run_one_episode(
                client,
                args.url,
                model,
                t,
                sem,
                temperature=args.eval_temp,
                max_turns=eval_max_turns,
                allow_prune=False,
                max_tokens=eval_max_tok,
                is_eval=True,
            )
            for t in EVAL_TASKS
        ])
        n_pass = sum(1 for r in results if r["passed"])
        mean_tok = statistics.mean(r["completion_tokens"] for r in results)
        mean_turns = statistics.mean(r["turns"] for r in results)
        total_errs = sum(r["tool_errors"] for r in results)
        total_causal = sum(r.get("causal_batch_violations", 0) for r in results)
        par_rate = sum(1 for r in results if r.get("parallel_batches", 0) > 0) / max(1, len(results))
        summary = {
            "arm": args.arm,
            "model": model,
            "effort": 75,
            "eval_temp": args.eval_temp,
            "passed": n_pass,
            "total": len(EVAL_TASKS),
            "pass_rate": round(n_pass / max(1, len(EVAL_TASKS)), 4),
            "mean_tokens": round(mean_tok, 1),
            "mean_turns": round(mean_turns, 2),
            "total_tool_errors": total_errs,
            "total_causal_batch_violations": total_causal,
            "parallel_batch_task_rate": round(par_rate, 3),
            "wall_s": round(time.time() - t0, 1),
            "items": [
                {k: v for k, v in r.items() if k not in ("messages", "tools")}
                for r in results
            ],
        }
        (out_dir / f"{args.arm}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        with (out_dir / f"{args.arm}_traces.jsonl").open("w", encoding="utf-8") as tf:
            for r in results:
                tf.write(json.dumps({k: v for k, v in r.items() if k != "tools"}, ensure_ascii=False) + "\n")
        print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--eval", action="store_true", help="Run strictly disjoint held-out DSH+Hermes efficiency benchmark")
    ap.add_argument("--arm", default="stock")
    ap.add_argument("--eval-out", default=str(_WS_ROOT / "dsv41-loop-eval/results/dsh_hermes_bench"))
    ap.add_argument("--eval-temp", type=float, default=0.0, help="Sampling temperature for --eval (0.0 greedy or 1.0 DS-V4.1 default)")
    ap.add_argument("--url", default="http://127.0.0.1:18092/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--dpo-out", default=str(DEFAULT_DPO_OUT))
    ap.add_argument("--harness", choices=["all", "dsh", "hermes"], default="all")
    ap.add_argument("--m-target", type=int, default=12)
    ap.add_argument("--wave-size", type=int, default=4)
    ap.add_argument("--task-parallel", type=int, default=3)
    ap.add_argument("--prune-factor", type=float, default=1.65)
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--eval-max-turns", type=int, default=16)
    ap.add_argument("--eval-max-tokens", type=int, default=16384)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=0.65)
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if args.eval:
        asyncio.run(run_eval(args))
        return
    asyncio.run(generate_train(args))


if __name__ == "__main__":
    main()
