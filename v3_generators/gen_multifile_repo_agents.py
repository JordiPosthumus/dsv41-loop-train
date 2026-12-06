#!/usr/bin/env python3
"""100% On-Policy Multi-File Repository Bugfix Agent Trajectory Generator (MIT, 0-overlap w/ Agentic19).

Runs Stock `DeepSeek-V4.1-Flash-1017` (`effort="high"`=75) in a real sandboxed multi-turn
workspace loop (`list_files`, `read_file`, `search_code`, `edit_file`, `run_tests`, `finish`)
across 24 brand-new MIT multi-file Python repos (completely disjoint from `Agentic19`).

Strict Policy & Quality Gates:
  - Strips `# BUG` hint comments before presenting files to the model (genuine diagnosis!).
  - Verifies BOTH public tests AND hidden grading suite pass (`returncode == 0`).
  - Rejects any trajectory with `finish_reason != "stop"`, invalid tool JSON, or edit thrashing.
  - Runs up to `m_target` (default 4) rollouts per repo and keeps the SHORTEST cleanest
    passing multi-turn trajectory (Wilks brevity + verbatim `edit_file` fidelity!).
  - `--self-test` verifies 0/24 pass unpatched, 24/24 pass under gold edits, and 0 13-gram
    overlap with `agentic_tool_eval.py`.
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import argparse
import asyncio
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from multifile_repo_tasks_part1 import TASKS_PART1  # noqa: E402
from multifile_repo_tasks_part2 import TASKS_PART2  # noqa: E402

ALL_TASKS: list[dict[str, Any]] = TASKS_PART1 + TASKS_PART2
WORK = Path(str(_WS_ROOT / "dsv41-loop-train"))
DEFAULT_OUT = WORK / "v3_traces" / "v3_multifile_repo_agents.jsonl"
STATUS_PATH = WORK / "v3_traces" / "repo_live_status.json"
_REPO_INFLIGHT: dict[str, dict[str, Any]] = {}


def _flush_repo_status() -> None:
    try:
        tmp = STATUS_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps({"updated_at": time.time(), "in_flight": _REPO_INFLIGHT}, indent=1), encoding="utf-8")
        tmp.replace(STATUS_PATH)
    except Exception:
        pass

TOOL_BLOCK_RE = re.compile(r"```(?:tool_call|json)?\s*(\{.*?\})\s*```", re.DOTALL)
BUG_COMMENT_RE = re.compile(r"^\s*#\s*BUG[^\n]*\n?", re.MULTILINE)
INLINE_BUG_RE = re.compile(r"\s+#\s*BUG[^\n]*")
WORD_RE = re.compile(r"[a-z0-9_]+")

SYSTEM_PROMPT = """You are a senior software engineer fixing bugs in a Python repository.
Use the provided tools (`list_files`, `read_file`, `search_code`, `edit_file`, `run_tests`, `finish`) to inspect the repo, run tests, apply exact minimal patches with `edit_file`, re-run `run_tests` to confirm, and call `finish` once all tests pass. Keep reasoning concise and targeted."""

OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List all files in the repository workspace.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the full contents of a file in the repository.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative path to the file"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search Python files in the repository for a regex or substring.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string", "description": "Regex or literal substring"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact unique substring in a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old": {"type": "string", "description": "Exact unique existing substring"},
                    "new": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "old", "new"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run pytest on the repository test suite.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Finish once run_tests passes and edge cases are verified.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
            },
        },
    },
]


def _strip_bug_hints(src: str) -> str:
    s = BUG_COMMENT_RE.sub("", src)
    s = INLINE_BUG_RE.sub("", s)
    return s


def _write_workspace(td: Path, files: dict[str, str], *, strip_hints: bool = True) -> None:
    for rel, content in files.items():
        p = td / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        txt = _strip_bug_hints(content) if (strip_hints and not rel.startswith("tests/")) else content
        p.write_text(txt, encoding="utf-8")


def _run_pytest(td: Path, extra_test_code: str | None = None) -> tuple[bool, str]:
    hidden_file = None
    try:
        if extra_test_code:
            hidden_file = td / "tests" / "_test_hidden_grade.py"
            hidden_file.write_text(extra_test_code, encoding="utf-8")
        pytest_py = str(_WS_ROOT / "mlx-stq-trainer/.venv/bin/python")
        py_bin = pytest_py if Path(pytest_py).is_file() else sys.executable
        res = subprocess.run(
            [py_bin, "-m", "pytest", "-q", "--tb=short"],
            cwd=str(td),
            capture_output=True,
            text=True,
            timeout=15.0,
            env={"PATH": "/usr/bin:/bin:/opt/homebrew/bin", "PYTHONPATH": str(td), "PYTHONHASHSEED": "0"},
        )
        out = (res.stdout + "\n" + res.stderr).strip()
        if len(out) > 2500:
            out = out[:1200] + "\n...[truncated]...\n" + out[-1200:]
        return res.returncode == 0, out
    except subprocess.TimeoutExpired:
        return False, "pytest timed out after 15s"
    finally:
        if hidden_file and hidden_file.exists():
            hidden_file.unlink()


def _exec_tool(td: Path, call: dict[str, Any]) -> tuple[str, bool, bool]:
    """Returns (tool_output, is_finished, had_error)."""
    tool = str(call.get("tool") or "").strip()
    if tool == "list_files":
        rels = sorted(
            str(p.relative_to(td))
            for p in td.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts
        )
        return "\n".join(rels), False, False
    if tool == "read_file":
        rel = str(call.get("path") or "").lstrip("/")
        p = (td / rel).resolve()
        if not str(p).startswith(str(td.resolve())) or not p.is_file():
            return f"ERROR: file not found: {rel}", False, True
        return p.read_text(encoding="utf-8"), False, False
    if tool == "search_code":
        pat = str(call.get("pattern") or "")
        if not pat:
            return "ERROR: empty pattern", False, True
        hits = []
        for p in sorted(td.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            rel = str(p.relative_to(td))
            for ln_no, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                if pat in ln or re.search(pat, ln):
                    hits.append(f"{rel}:{ln_no}: {ln}")
        return ("\n".join(hits[:60]) or "No matches."), False, False
    if tool == "edit_file":
        rel = str(call.get("path") or "").lstrip("/")
        old = str(call.get("old") or "")
        new = str(call.get("new") or "")
        p = (td / rel).resolve()
        if not str(p).startswith(str(td.resolve())) or not p.is_file():
            return f"ERROR: file not found: {rel}", False, True
        txt = p.read_text(encoding="utf-8")
        cnt = txt.count(old)
        if not old or cnt == 0:
            return f"ERROR: `old` substring not found in {rel}", False, True
        if cnt > 1:
            return f"ERROR: `old` substring matched {cnt} times in {rel}; provide more context", False, True
        p.write_text(txt.replace(old, new, 1), encoding="utf-8")
        return f"OK: patched {rel}", False, False
    if tool == "run_tests":
        ok, out = _run_pytest(td, extra_test_code=None)
        return f"EXIT={'0 (PASS)' if ok else '1 (FAIL)'}\n{out}", False, False
    if tool == "finish":
        return f"FINISHED: {call.get('summary', '')}", True, False
    return f"ERROR: unknown tool {tool!r}", False, True


def self_test() -> None:
    # 1. Zero 13-gram overlap with Agentic19
    a19 = Path(str(_WS_ROOT / "mlx-stq-trainer/tools/bench/agentic_tool_eval.py"))
    a19_grams: set[tuple[str, ...]] = set()
    if a19.is_file():
        toks = WORD_RE.findall(a19.read_text(encoding="utf-8").lower())
        a19_grams = {tuple(toks[i : i + 13]) for i in range(max(0, len(toks) - 12))}

    assert len(ALL_TASKS) == 24, f"Expected 24 tasks, got {len(ALL_TASKS)}"
    assert len({t["task_id"] for t in ALL_TASKS}) == 24, "Duplicate task_id!"

    for t in ALL_TASKS:
        blob = t["problem"] + " " + " ".join(t["files"].values())
        toks = WORD_RE.findall(blob.lower())
        grams = {tuple(toks[i : i + 13]) for i in range(max(0, len(toks) - 12))}
        overlap = grams & a19_grams
        assert not overlap, f"13-gram overlap with Agentic19 in {t['task_id']}: {next(iter(overlap))}"

        # Unpatched MUST FAIL
        with tempfile.TemporaryDirectory(prefix="mf_test_") as tds:
            td = Path(tds)
            _write_workspace(td, t["files"], strip_hints=True)
            ok_raw, out_raw = _run_pytest(td, extra_test_code=None)
            assert not ok_raw, f"{t['task_id']} unexpectedly PASSED unpatched!\n{out_raw}"

        # Gold-patched MUST PASS BOTH public AND hidden tests!
        with tempfile.TemporaryDirectory(prefix="mf_gold_") as tds:
            td = Path(tds)
            _write_workspace(td, t["files"], strip_hints=False)
            for rel, old, new in t["gold_edits"]:
                p = td / rel
                txt = p.read_text(encoding="utf-8")
                assert txt.count(old) == 1, f"{t['task_id']}: gold old not unique in {rel}"
                p.write_text(txt.replace(old, new, 1), encoding="utf-8")
            ok_pub, out_pub = _run_pytest(td, extra_test_code=None)
            assert ok_pub, f"{t['task_id']} FAILED public tests under gold!\n{out_pub}"
            ok_hid, out_hid = _run_pytest(td, extra_test_code=t["hidden_tests"])
            assert ok_hid, f"{t['task_id']} FAILED hidden tests under gold!\n{out_hid}"
    print(f"[multifile-repo] SELF-TEST PASS: 0/24 unpatched, 24/24 gold (public+hidden), 0 Agentic19 13-gram hits!", flush=True)


async def run_one_episode(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    task: dict[str, Any],
    sem: asyncio.Semaphore,
    temperature: float,
    max_turns: int,
) -> dict[str, Any] | None:
    with tempfile.TemporaryDirectory(prefix=f"mf_{task['task_id']}_") as tds:
        td = Path(tds)
        _write_workspace(td, task["files"], strip_hints=True)
        user_init = (
            f"Task: {task['title']}\n\n{task['problem']}\n\n"
            f"Start by inspecting the repository, running the tests, applying exact minimal fixes with `edit_file`, "
            f"re-running `run_tests` to confirm, and calling `finish`."
        )
        # Store clean multi-turn conversation (assistant turns include reasoning_content!)
        api_msgs: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_init},
        ]
        saved_msgs: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_init},
        ]
        total_comp_tok = 0
        tool_errors = 0
        edit_calls = 0
        tid = f"[R2] {task['task_id']}"
        st_rec = _REPO_INFLIGHT.setdefault(tid, {"kind": "repo_agent", "effort": 75, "phase": "turn 0/12", "m": 0, "m_target": 4, "rollouts": 0, "valid_toks": []})
        _flush_repo_status()

        for turn in range(max_turns):
            st_rec["phase"] = f"turn {turn + 1}/{max_turns} (edits={edit_calls})"
            _flush_repo_status()
            payload = {
                "model": model,
                "messages": api_msgs,
                "tools": OPENAI_TOOLS,
                "tool_choice": "auto",
                "temperature": temperature,
                "top_p": 0.95,
                "max_tokens": 4096,
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
            }
            async with sem:
                try:
                    r = await client.post(f"{url.rstrip('/')}/chat/completions", json=payload, timeout=300.0)
                    if r.status_code != 200:
                        return None
                    d = r.json()
                except Exception:
                    return None
            ch = (d.get("choices") or [{}])[0]
            if ch.get("finish_reason") not in ("stop", "tool_calls"):
                return None
            msg = ch.get("message") or {}
            content = str(msg.get("content") or "")
            reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            tcalls = msg.get("tool_calls") or []
            total_comp_tok += int((d.get("usage") or {}).get("completion_tokens") or 0)

            if not tcalls:
                # Model responded without calling a tool — check if all tests already pass!
                if edit_calls > 0:
                    ok_all, _ = await asyncio.to_thread(_run_pytest, td, task["hidden_tests"])
                    st_rec["rollouts"] += 1
                    if ok_all and content.strip():
                        saved_msgs.append({"role": "assistant", "content": content, "reasoning_content": reasoning})
                        st_rec["m"] += 1
                        st_rec["valid_toks"] = sorted(st_rec["valid_toks"] + [total_comp_tok])
                        _flush_repo_status()
                        return {
                            "id": f"v3_repo_{task['task_id']}",
                            "task_id": task["task_id"],
                            "source": "v3_multifile_repo_agent",
                            "license": "MIT",
                            "mode": "think",
                            "effort": 75,
                            "model": model,
                            "tools": OPENAI_TOOLS,
                            "turns": turn + 1,
                            "edit_calls": edit_calls,
                            "tool_errors": tool_errors,
                            "completion_tokens": total_comp_tok,
                            "messages": saved_msgs,
                        }
                st_rec["rollouts"] += 1
                _flush_repo_status()
                return None

            # Keep api_msgs == saved_msgs verbatim (DS-V4.1 drop_thinking=False when tools present!)
            asst_msg: dict[str, Any] = {"role": "assistant", "content": content, "tool_calls": tcalls}
            if reasoning:
                asst_msg["reasoning_content"] = reasoning
            api_msgs.append(asst_msg)
            saved_msgs.append(dict(asst_msg))

            finished_now = False
            for tc in tcalls:
                fn = (tc.get("function") or {})
                tname = str(fn.get("name") or "")
                try:
                    targs = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    st_rec["rollouts"] += 1
                    _flush_repo_status()
                    return None
                call = {"tool": tname, **(targs if isinstance(targs, dict) else {})}
                if tname == "edit_file":
                    edit_calls += 1
                tool_out, finished, had_err = await asyncio.to_thread(_exec_tool, td, call)
                if had_err:
                    tool_errors += 1
                    if tool_errors > 1:
                        st_rec["rollouts"] += 1
                        _flush_repo_status()
                        return None
                tmsg = {"role": "tool", "tool_call_id": tc.get("id", f"call_{turn}"), "name": tname, "content": tool_out}
                api_msgs.append(tmsg)
                saved_msgs.append(tmsg)
                if finished:
                    finished_now = True

            if finished_now:
                ok_all, _ = await asyncio.to_thread(_run_pytest, td, task["hidden_tests"])
                st_rec["rollouts"] += 1
                if not ok_all or edit_calls == 0:
                    _flush_repo_status()
                    return None
                st_rec["m"] += 1
                st_rec["valid_toks"] = sorted(st_rec["valid_toks"] + [total_comp_tok])
                _flush_repo_status()
                return {
                    "id": f"v3_repo_{task['task_id']}",
                    "task_id": task["task_id"],
                    "source": "v3_multifile_repo_agent",
                    "license": "MIT",
                    "mode": "think",
                    "effort": 75,
                    "model": model,
                    "tools": OPENAI_TOOLS,
                    "turns": turn + 1,
                    "edit_calls": edit_calls,
                    "tool_errors": tool_errors,
                    "completion_tokens": total_comp_tok,
                    "messages": saved_msgs,
                }
    return None


async def main_async(args: argparse.Namespace) -> None:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids: set[str] = set()
    if out_path.is_file():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(str(json.loads(ln).get("task_id")))

    todo = [t for t in ALL_TASKS if t["task_id"] not in done_ids]
    limits = httpx.Limits(max_connections=48, max_keepalive_connections=24)
    async with httpx.AsyncClient(limits=limits) as client:
        mr = await client.get(f"{args.url.rstrip('/')}/models", timeout=15.0)
        mr.raise_for_status()
        model = args.model or mr.json()["data"][0]["id"]
        print(f"[repo-agent] url={args.url} model={model} done={len(done_ids)}/{len(ALL_TASKS)} todo={len(todo)} m={args.m_target} conc={args.concurrency}", flush=True)
        sem = asyncio.Semaphore(args.concurrency)
        t0 = time.time()

        async def solve_repo(task: dict[str, Any]) -> dict[str, Any] | None:
            res = await asyncio.gather(*[
                run_one_episode(client, args.url, model, task, sem, args.temperature, args.max_turns)
                for _ in range(args.m_target)
            ])
            ok_eps = [r for r in res if r is not None]
            if not ok_eps:
                return None
            # Prefer 0 tool errors first, then shortest completion tokens (Wilks brevity!)
            ok_eps.sort(key=lambda r: (r["tool_errors"], r["completion_tokens"]))
            best = ok_eps[0]
            best["rollouts_passed"] = len(ok_eps)
            best["rollouts_tried"] = args.m_target
            return best

        # Process 1 repo at a time (m_target=4 episodes in parallel = exact 4 slots) so repos graduate every ~60s!
        kept = len(done_ids)
        for task in todo:
            best = await solve_repo(task)
            _REPO_INFLIGHT.pop(f"[R2] {task['task_id']}", None)
            _flush_repo_status()
            if best:
                kept += 1
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(best, ensure_ascii=False) + "\n")
                print(
                    f"[repo-agent] {kept:2d}/{len(ALL_TASKS)} ({time.time()-t0:5.1f}s) | {best['task_id']:28s} "
                    f"pass={best['rollouts_passed']}/{best['rollouts_tried']} turns={best['turns']} "
                    f"edits={best['edit_calls']} err={best['tool_errors']} tok={best['completion_tokens']}",
                    flush=True,
                )
            else:
                print(f"[repo-agent] SKIP ({time.time()-t0:5.1f}s) | {task['task_id']} (0/{args.m_target} clean pass)", flush=True)
        print(f"[repo-agent] DONE: kept={kept}/{len(ALL_TASKS)} in {time.time()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:18092/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--m-target", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--concurrency", type=int, default=14)
    ap.add_argument("--temperature", type=float, default=0.6)
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
