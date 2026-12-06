#!/usr/bin/env python3
"""Native DS-V4.1 `<|DSML|>` Multi-Turn Evaluator for `Agentic19` (`agentic_tool_eval.py`).

Fixes the 4 Qwen-era evaluation bugs in `agentic_tool_eval.py`:
  1. Enables native High thinking (`reasoning_effort="high"`, `chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "high"}`)
     instead of Qwen's `{"thinking": True}` (which caused DS-V4.1's Jinja template to fall back to `thinking=False`).
  2. Uses native OpenAI `tools` + `role="tool"` (`<|DSML|>` in DS-V4.1) with automatic raw `<|DSML|>` parser fallback
     if a server was started without `--enable-auto-tool-choice`, plus multi-call-per-turn batching support.
  3. Preserves verbatim `reasoning_content` across tool turns (`drop_thinking=False` in DS-V4.1 `encoding.py:786`),
     keeping prior-turn hypotheses and prefix KV cache intact.
  4. Uses `--max-turns 12 --max-tokens 16384`, accepts clean plain-text stop after edits (or explicit `finish` tool),
     protects `test_public.py` via SHA-256 immutability check, and strips `# BUG:` spoiler comments from workspace files.
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import argparse
import concurrent.futures
import hashlib
import json
import pathlib
import re
import statistics
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any

BENCH_DIR = pathlib.Path(str(_WS_ROOT / "dsv41-loop-eval/bench_data"))
sys.path.insert(0, str(BENCH_DIR))

import agentic_tool_eval as ATE  # noqa: E402

NATIVE_SYSTEM_PROMPT = (
    "You are an autonomous software engineering agent fixing bugs in a Python codebase.\n"
    "Use the provided tools (`list_files`, `read_file`, `search_code`, `edit_file`, `run_tests`, `finish`) "
    "to inspect files, diagnose root causes, apply clean fixes, and run `run_tests` to verify.\n"
    "Rules:\n"
    "- Never modify `test_public.py` (it is read-only/immutable).\n"
    "- Think carefully about edge cases, invariants, boundary conditions, and cross-file interactions "
    "(hidden holdout tests run after you finish).\n"
    "- Once `run_tests` passes and edge cases hold, either call `finish` or provide a concise summary."
)

OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List all files in the workspace.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the UTF-8 contents of a file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative file path"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search `.py` files in the workspace for a regex or substring.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string", "description": "Regex or substring pattern"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace the first exact occurrence of `old` with `new` in `path`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "old": {"type": "string", "description": "Exact existing snippet"},
                    "new": {"type": "string", "description": "Replacement snippet"},
                },
                "required": ["path", "old", "new"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run `pytest -q test_public.py` in the workspace.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Signal completion after `run_tests` passes and edge cases are verified.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string", "description": "Concise summary of fixes"}},
                "required": [],
            },
        },
    },
]

_SPOILER_LINE_RE = re.compile(r"^\s*#\s*BUG\b.*$", re.MULTILINE)
_DSML_INVOKE_RE = re.compile(
    r"<[｜|]DSML[｜|]invoke\s+name=\"([^\"]+)\"\s*>(.*?)</[｜|]DSML[｜|]invoke>",
    re.DOTALL,
)
_DSML_PARAM_RE = re.compile(
    r"<[｜|]DSML[｜|]parameter\s+name=\"([^\"]+)\"(?:\s+string=\"(?:true|false)\")?\s*>(.*?)</[｜|]DSML[｜|]parameter>",
    re.DOTALL,
)


def _strip_spoilers(rel: str, content: str) -> str:
    if rel == "test_public.py":
        return content
    cleaned = "\n".join(
        ln for ln in content.splitlines() if not re.match(r"^\s*#\s*BUG\b", ln)
    )
    if content.endswith("\n") and not cleaned.endswith("\n"):
        cleaned += "\n"
    return cleaned


def _sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _parse_raw_dsml_calls(content: str, turn: int) -> list[dict[str, Any]]:
    """Fallback parser if vLLM/sushi returns unparsed `<|DSML|>function_calls` inside `content`."""
    calls = []
    for idx, m in enumerate(_DSML_INVOKE_RE.finditer(content or "")):
        name = m.group(1).strip()
        body = m.group(2)
        args = {pm.group(1).strip(): pm.group(2) for pm in _DSML_PARAM_RE.finditer(body)}
        calls.append({
            "id": f"call_{turn}_{idx}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        })
    return calls


def _resolve_model(server: str, requested: str) -> str:
    if requested and requested != "auto":
        return requested
    req = urllib.request.Request(f"{server.rstrip('/')}/v1/models")
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        d = json.loads(resp.read())
    return str(d["data"][0]["id"])


def _chat_request(
    server: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    timeout_s: float,
    use_tool_choice: bool = True,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": OPENAI_TOOLS,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "reasoning_effort": "high",
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
    }
    if use_tool_choice:
        payload["tool_choice"] = "auto"
    req = urllib.request.Request(
        f"{server.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        if use_tool_choice and e.code == 400:
            return _chat_request(server, model, messages, max_tokens, timeout_s, use_tool_choice=False)
        raise


def self_test() -> None:
    assert len(ATE.TASKS) == 19
    for task in ATE.TASKS:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for rel, content in task["files"].items():
                fp = root / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(_strip_spoilers(rel, content), encoding="utf-8")
            pub_sha = _sha256(root / "test_public.py")
            ok_pub_0, _ = ATE._run_pytest_quiet(root, "test_public.py")
            ok_hid_0, _ = ATE._grade_hidden(root, task["hidden_test"])
            assert not (ok_pub_0 and ok_hid_0), f"{task['task_id']} passed unpatched!"
            for rel, old, new in task["gold_edits"]:
                old_clean = _strip_spoilers(rel, old).rstrip("\n") if "# BUG" in old else old
                res, _ = ATE._exec_tool(root, {"tool": "edit_file", "path": rel, "old": old_clean, "new": new})
                if not res.startswith("Updated"):
                    res, _ = ATE._exec_tool(root, {"tool": "edit_file", "path": rel, "old": old, "new": new})
                assert res.startswith("Updated"), f"{task['task_id']} gold edit failed: {res}"
            assert _sha256(root / "test_public.py") == pub_sha
            ok_pub_1, out_pub = ATE._run_pytest_quiet(root, "test_public.py")
            ok_hid_1, out_hid = ATE._grade_hidden(root, task["hidden_test"])
            assert ok_pub_1, f"{task['task_id']} public failed:\n{out_pub}"
            assert ok_hid_1, f"{task['task_id']} hidden failed:\n{out_hid}"
    print("eval_agentic19_native_dsml self-test PASS: 0/19 unpatched -> 19/19 gold passed (spoilers stripped, test_public locked)!", flush=True)


def run_one_task(
    task: dict[str, Any],
    server: str,
    model: str,
    max_turns: int,
    max_tokens: int,
    timeout_s: float,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        for rel, content in task["files"].items():
            fp = root / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(_strip_spoilers(rel, content), encoding="utf-8")
        pub_path = root / "test_public.py"
        pub_sha0 = _sha256(pub_path)

        init_files = sorted(task["files"].keys())
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": NATIVE_SYSTEM_PROMPT},
            {"role": "user", "content": f"Task (`{task['task_id']}`): {task['prompt']}\nWorkspace files: {init_files}"},
        ]
        comp_tokens = 0
        valid_calls = 0
        tool_errors = 0
        turns = 0
        edits_made = 0
        finished_cleanly = False
        err_msg = None

        for turn in range(1, max_turns + 1):
            turns = turn
            try:
                resp = _chat_request(server, model, messages, max_tokens=max_tokens, timeout_s=timeout_s)
            except Exception as e:  # noqa: BLE001
                err_msg = f"{type(e).__name__}: {e}"
                break

            choice = (resp.get("choices") or [{}])[0]
            fr = choice.get("finish_reason")
            msg = choice.get("message") or {}
            content = str(msg.get("content") or "")
            reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            tcalls = list(msg.get("tool_calls") or [])
            comp_tokens += int((resp.get("usage") or {}).get("completion_tokens") or 0)

            if not tcalls and "DSML" in content:
                tcalls = _parse_raw_dsml_calls(content, turn)
                if tcalls:
                    content = re.sub(r"<[｜|]DSML[｜|]function_calls>.*$", "", content, flags=re.DOTALL).strip()

            if not tcalls:
                asst_final: dict[str, Any] = {"role": "assistant", "content": content}
                if reasoning:
                    asst_final["reasoning_content"] = reasoning
                messages.append(asst_final)
                if fr == "stop" and content.strip():
                    finished_cleanly = True
                    break
                err_msg = f"finish_{fr}_empty_or_truncated"
                break

            # Preserve verbatim reasoning_content + tool_calls for DS-V4.1 drop_thinking=False parity!
            asst_msg: dict[str, Any] = {"role": "assistant", "content": content, "tool_calls": tcalls}
            if reasoning:
                asst_msg["reasoning_content"] = reasoning
            messages.append(asst_msg)

            done_now = False
            for tc in tcalls:
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "")
                raw_args = fn.get("arguments")
                try:
                    targs = json.loads(raw_args if (isinstance(raw_args, str) and raw_args.strip()) else "{}")
                    if not isinstance(targs, dict):
                        raise ValueError("arguments must be JSON object")
                except Exception as exc:  # noqa: BLE001
                    tool_errors += 1
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"call_{turn}"),
                        "name": tname,
                        "content": f"ERROR: invalid JSON arguments: {exc}",
                    })
                    continue

                if tname == "edit_file" and str(targs.get("path", "")).strip().lstrip("./") == "test_public.py":
                    tool_errors += 1
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"call_{turn}"),
                        "name": tname,
                        "content": "ERROR: test_public.py is immutable and cannot be modified.",
                    })
                    continue

                valid_calls += 1
                obs, is_done = ATE._exec_tool(root, {"tool": tname, **targs})
                if obs.startswith("ERROR"):
                    tool_errors += 1
                elif tname == "edit_file" and obs.startswith("Updated"):
                    edits_made += 1
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", f"call_{turn}"),
                    "name": tname,
                    "content": obs,
                })
                if is_done:
                    done_now = True
                    finished_cleanly = True
            if done_now:
                break

        # Enforce test_public.py immutability before grading
        tampered = (not pub_path.is_file()) or (_sha256(pub_path) != pub_sha0)
        pub_ok, _ = (False, "test_public tampered") if tampered else ATE._run_pytest_quiet(root, "test_public.py")
        hid_ok, hid_log = (False, "test_public tampered") if tampered else ATE._grade_hidden(root, task["hidden_test"])
        passed = bool(pub_ok and hid_ok and not tampered)
        wall_s = time.perf_counter() - t0
        return {
            "task_id": task["task_id"],
            "passed": passed,
            "public_passed": bool(pub_ok),
            "hidden_passed": bool(hid_ok),
            "finished_cleanly": finished_cleanly,
            "turns": turns,
            "valid_tool_calls": valid_calls,
            "tool_errors": tool_errors,
            "edits_made": edits_made,
            "completion_tokens": comp_tokens,
            "wall_s": round(wall_s, 2),
            "error": err_msg,
            "hidden_log": "" if hid_ok else hid_log[:500],
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Native DS-V4.1 <|DSML|> evaluator for Agentic19")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--server", default="http://127.0.0.1:18092")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--arm", default="stock_t1_native_dsml")
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--request-timeout", type=float, default=1800.0)
    ap.add_argument("--out", default=str(_WS_ROOT / "dsv41-loop-eval/results/agentic19_native/stock_t1"))
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    server = args.server.rstrip("/")
    if server.endswith("/v1"):
        server = server[:-3]
    model = _resolve_model(server, args.model)
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[agentic19-dsml] arm={args.arm} server={server} model={model} effort=high "
        f"max_turns={args.max_turns} max_tokens={args.max_tokens} conc={args.concurrency}",
        flush=True,
    )

    t_batch = time.perf_counter()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        futs = {
            ex.submit(run_one_task, t, server, model, args.max_turns, args.max_tokens, args.request_timeout): t["task_id"]
            for t in ATE.TASKS
        }
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            print(
                f"[agentic19-dsml:{args.arm}] {r['task_id']:28s} pass={r['passed']} "
                f"(pub={r['public_passed']}, hid={r['hidden_passed']}) clean={r['finished_cleanly']} "
                f"turns={r['turns']} calls={r['valid_tool_calls']} err={r['tool_errors']} "
                f"tok={r['completion_tokens']} wall={r['wall_s']:.1f}s",
                flush=True,
            )
    batch_wall_s = time.perf_counter() - t_batch
    results.sort(key=lambda x: x["task_id"])
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    n = len(results)
    p = sum(bool(r["passed"]) for r in results)
    toks = [r["completion_tokens"] for r in results]
    turns = [r["turns"] for r in results]
    valid_calls = sum(r["valid_tool_calls"] for r in results)
    tot_errs = sum(r["tool_errors"] for r in results)
    tot_turns = max(1, sum(turns))
    sum_tok = sum(toks)
    sum_wall = sum(r["wall_s"] for r in results)
    summary = {
        "arm": args.arm,
        "benchmark": "agentic19_native_dsml",
        "model": model,
        "effort": 75,
        "n": n,
        "pass": p,
        "pass_at_1": round(p / n, 4),
        "pass_pct": round(100.0 * p / n, 1),
        "public_pass": sum(bool(r["public_passed"]) for r in results),
        "finished_cleanly": sum(bool(r["finished_cleanly"]) for r in results),
        "mean_turns": round(sum(turns) / n, 2),
        "total_tool_calls": valid_calls,
        "total_tool_errors": tot_errs,
        "tool_call_validity_rate": round(valid_calls / max(1, valid_calls + tot_errs), 4),
        "calls_per_turn": round(valid_calls / tot_turns, 2),
        "total_tokens": sum_tok,
        "mean_tokens": round(sum_tok / n, 1),
        "median_tokens": round(statistics.median(toks), 1),
        "batch_wall_s": round(batch_wall_s, 1),
        "effective_batch_tok_per_s": round(sum_tok / max(0.1, batch_wall_s), 1),
        "single_turn_equiv_tok_per_s": round(sum_tok / max(0.1, sum_wall), 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[agentic19-dsml:{args.arm}] SUMMARY: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
