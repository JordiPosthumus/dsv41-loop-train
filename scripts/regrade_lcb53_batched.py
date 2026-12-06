#!/usr/bin/env python3
"""Deterministic, Zero-Contention Batched Single-Sandbox LiveCodeBench v6 Regrader.

Why this exists:
  On macOS (especially when an M3 Ultra is simultaneously running heavy MLX GPU training),
  spawning 40-100 sequential `/usr/bin/sandbox-exec` subprocesses per AtCoder problem triggers
  `sandboxd` lock contention and artificial 3.0s per-case TLEs.

  This regrader uses the EXACT extraction, test-decoding, float-tolerant stdout matching, and
  functional-test logic from `dsv41-loop-eval/bench_data/lcb_eval.py`, executing ALL stdin test
  cases of a problem inside ONE single macOS `sandbox-exec` process (still enforcing strict
  per-case timeouts via `signal.alarm`, no network, and write-restricted temp dirs) — cutting
  `sandbox-exec` invocations by ~50x and eliminating macOS `sandboxd` TLE noise completely.

Writes:
  - `<dir>/results.regraded.jsonl`
  - `<dir>/summary.regraded.json` (with exact SHA-256 of raw `results.jsonl` + per-subset breakdown)
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

BENCH_DIR = Path(str(_WS_ROOT / "dsv41-loop-eval/bench_data"))
sys.path.insert(0, str(BENCH_DIR))

import lcb_eval as LCB  # noqa: E402

BATCH_STDIN_HARNESS = r'''
import io, json, math, os, re, signal, sys, traceback

_FLOAT_TOKEN_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+|\d+\.\d*[eE][+-]?\d+)$")

def _norm_stdout(s):
    return [line.strip() for line in s.strip().splitlines() if line.strip()]

def _stdout_matches(got_s, exp_s, tol=1e-6):
    got_lines = _norm_stdout(got_s)
    exp_lines = _norm_stdout(exp_s)
    if got_lines == exp_lines:
        return True
    if len(got_lines) != len(exp_lines):
        return False
    for gl, el in zip(got_lines, exp_lines):
        if gl == el:
            continue
        gtoks, etoks = gl.split(), el.split()
        if len(gtoks) != len(etoks):
            return False
        for gt, et in zip(gtoks, etoks):
            if gt == et:
                continue
            if not _FLOAT_TOKEN_RE.match(et):
                return False
            try:
                gv, ev = float(gt), float(et)
            except ValueError:
                return False
            if not (math.isfinite(gv) and math.isfinite(ev) and math.isclose(gv, ev, rel_tol=tol, abs_tol=tol)):
                return False
    return True

def _judge_arc195_c(inp_s, got_s, exp_s):
    it_in = iter(inp_s.split())
    it_exp = iter(exp_s.split())
    it_got = iter(got_s.split())
    try:
        t_cnt = int(next(it_in))
        for _ in range(t_cnt):
            r_cnt, b_cnt = int(next(it_in)), int(next(it_in))
            eb = next(it_exp)
            if eb.lower() == "no":
                gb = next(it_got)
                if gb != "No":
                    return False
                continue
            # Consume expected witness (3 * (R + B) tokens)
            k = r_cnt + b_cnt
            for _ in range(3 * k):
                next(it_exp)
            gb = next(it_got)
            if gb != "Yes":
                return False
            pieces = []
            seen = set()
            rc, bc = 0, 0
            for _ in range(k):
                p = next(it_got)
                rr = int(next(it_got))
                cc = int(next(it_got))
                if p == "R":
                    rc += 1
                elif p == "B":
                    bc += 1
                else:
                    return False
                if not (1 <= rr <= 10**9 and 1 <= cc <= 10**9):
                    return False
                if (rr, cc) in seen:
                    return False
                seen.add((rr, cc))
                pieces.append((p, rr, cc))
            if rc != r_cnt or bc != b_cnt:
                return False
            for i in range(k):
                p, r1, c1 = pieces[i]
                _, r2, c2 = pieces[(i + 1) % k]
                dr, dc = abs(r2 - r1), abs(c2 - c1)
                if p == "R":
                    if not ((dr == 1 and dc == 0) or (dr == 0 and dc == 1)):
                        return False
                else:
                    if not (dr == 1 and dc == 1):
                        return False
    except StopIteration:
        return False
    except ValueError:
        return False
    # Ensure no trailing garbage tokens
    try:
        next(it_got)
        return False
    except StopIteration:
        return True


def _judge_arc190_a(inp_s, got_s, exp_s):
    in_toks = inp_s.split()
    exp_toks = exp_s.split()
    got_toks = got_s.split()
    if not exp_toks or not got_toks:
        return False
    try:
        k_exp = int(exp_toks[0])
        if k_exp == -1:
            return got_toks == ["-1"]
        n, m = int(in_toks[0]), int(in_toks[1])
        if len(got_toks) != m + 1:
            return False
        k_got = int(got_toks[0])
        if k_got != k_exp:
            return False
        ops = [int(x) for x in got_toks[1:]]
    except ValueError:
        return False
    if any(op not in (0, 1, 2) for op in ops):
        return False
    if sum(1 for op in ops if op in (1, 2)) != k_exp:
        return False
    diff = [0] * (n + 2)
    for i, op in enumerate(ops):
        l = int(in_toks[2 + 2 * i])
        r = int(in_toks[3 + 2 * i])
        if op == 1:
            diff[l] += 1
            diff[r + 1] -= 1
        elif op == 2:
            if l > 1:
                diff[1] += 1
                diff[l] -= 1
            if r < n:
                diff[r + 1] += 1
                diff[n + 1] -= 1
    cur = 0
    for j in range(1, n + 1):
        cur += diff[j]
        if cur <= 0:
            return False
    return True


def _case_matches(qid, inp_s, got_s, exp_s):
    if qid == "arc195_c":
        return _judge_arc195_c(inp_s, got_s, exp_s)
    if qid == "arc190_a":
        return _judge_arc190_a(inp_s, got_s, exp_s)
    if qid == "abc392_d":
        return _stdout_matches(got_s, exp_s, tol=1e-8)
    if qid == "arc192_a":
        return [x.lower() for x in _norm_stdout(got_s)] == [x.lower() for x in _norm_stdout(exp_s)]
    return _stdout_matches(got_s, exp_s)


class _CaseTimeout(Exception):
    pass

def _on_alarm(signum, frame):
    raise _CaseTimeout()

def main():
    code_path, cases_path, per_case_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
    qid = sys.argv[4] if len(sys.argv) > 4 else ""
    code = open(code_path, "r", encoding="utf-8").read()
    cases = json.loads(open(cases_path, "r", encoding="utf-8").read())
    try:
        compiled = compile(code, "<solution>", "exec")
    except Exception as exc:
        print(json.dumps({"ok": False, "case": -1, "reason": f"compile:{type(exc).__name__}:{str(exc)[:100]}"}))
        return
    signal.signal(signal.SIGALRM, _on_alarm)
    orig_stdin, orig_stdout = sys.stdin, sys.stdout
    for idx, tc in enumerate(cases):
        raw_in = io.BytesIO(tc["input"].encode("utf-8"))
        raw_out = io.BytesIO()
        buf_in = io.TextIOWrapper(raw_in, encoding="utf-8")
        buf_out = io.TextIOWrapper(raw_out, encoding="utf-8")
        buf_out.close = lambda: None
        sys.stdin = buf_in
        sys.stdout = buf_out
        ns = {"__name__": "__main__"}
        try:
            signal.setitimer(signal.ITIMER_REAL, max(0.5, per_case_s))
            try:
                exec(compiled, ns, ns)
            except SystemExit as se:
                if se.code not in (None, 0):
                    sys.stdin, sys.stdout = orig_stdin, orig_stdout
                    print(json.dumps({"ok": False, "case": idx, "reason": f"sysexit:{se.code}"}))
                    return
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
        except _CaseTimeout:
            sys.stdin, sys.stdout = orig_stdin, orig_stdout
            print(json.dumps({"ok": False, "case": idx, "reason": f"tle>{per_case_s}s"}))
            return
        except Exception as exc:
            sys.stdin, sys.stdout = orig_stdin, orig_stdout
            print(json.dumps({"ok": False, "case": idx, "reason": f"exc:{type(exc).__name__}:{str(exc)[:120]}"}))
            return
        finally:
            try:
                buf_out.flush()
            except Exception:
                pass
            sys.stdin, sys.stdout = orig_stdin, orig_stdout
        got = raw_out.getvalue().decode("utf-8", errors="replace")
        if not _case_matches(qid, tc["input"], got, tc["output"]):
            print(json.dumps({"ok": False, "case": idx, "reason": "wrong_answer"}))
            return
    print(json.dumps({"ok": True, "cases": len(cases), "reason": "ok"}))

if __name__ == "__main__":
    main()
'''


def grade_one_batched(item: dict[str, Any], code: str | None, per_case_s: float = 10.0, use_sandbox_exec: bool = True) -> tuple[bool, str]:
    if not code:
        return False, "no_code"
    tests = LCB.decode_lcb_tests(item)
    if not tests:
        return False, "no_tests"
    if tests[0].get("testtype", "stdin") == "functional":
        if use_sandbox_exec:
            ok = LCB.grade_livecodebench(item, code, timeout_s=max(15.0, per_case_s))
            return ok, "ok" if ok else "functional_fail"
        meta = json.loads(item["metadata"]) if isinstance(item["metadata"], str) else (item["metadata"] or {})
        fn_name = meta.get("func_name")
        if not fn_name:
            return False, "no_func_name"
        runner = (LCB.LCB_IMPORTS + code + "\n\n" + "import json as _json, math as _math, sys as _sys\n"
                  + "def _eq(g, e):\n"
                  + "    if isinstance(g, tuple): g = list(g)\n"
                  + "    if isinstance(e, float) and isinstance(g, (int, float)) and not isinstance(g, bool):\n"
                  + "        return _math.isfinite(g) and _math.isclose(float(g), e, rel_tol=1e-5, abs_tol=1e-5)\n"
                  + "    if isinstance(e, list) and isinstance(g, list) and len(e) == len(g):\n"
                  + "        return all(_eq(x, y) for x, y in zip(g, e))\n"
                  + "    return (type(g) is type(e) and g == e) if (isinstance(e, bool) or isinstance(g, bool)) else g == e\n"
                  + "_cases = _json.loads(_sys.stdin.read())\n"
                  + "_sol = Solution() if 'Solution' in globals() else None\n"
                  + f"_fn = getattr(_sol, {fn_name!r}, globals().get({fn_name!r}))\n"
                  + "assert _fn is not None\n" + "for _tc in _cases:\n"
                  + "    _args = [_json.loads(_l) for _l in _tc['input'].splitlines() if _l.strip()]\n"
                  + "    _exp = _json.loads(_tc['output'])\n" + "    _got = _fn(*_args)\n"
                  + "    assert _eq(_got, _exp), f'{_got!r} != {_exp!r}'\n")
        try:
            proc = subprocess.run([sys.executable, "-c", runner], input=json.dumps(tests), capture_output=True, text=True, timeout=max(15.0, per_case_s))
            return proc.returncode == 0, "ok" if proc.returncode == 0 else "functional_fail"
        except Exception as exc:
            return False, f"functional_exc:{type(exc).__name__}"

    with tempfile.TemporaryDirectory(prefix="lcb_regrade_") as td_s:
        td = Path(td_s)
        code_p = td / "sol.py"
        cases_p = td / "cases.json"
        harness_p = td / "harness.py"
        code_p.write_text(LCB.LCB_IMPORTS + code + "\n", encoding="utf-8")
        cases_p.write_text(json.dumps(tests), encoding="utf-8")
        harness_p.write_text(BATCH_STDIN_HARNESS, encoding="utf-8")
        total_to = max(30.0, len(tests) * per_case_s + 10.0)
        qid_s = str(item.get("question_id") or "")
        cmd = [sys.executable, str(harness_p), str(code_p), str(cases_p), str(per_case_s), qid_s]
        try:
            proc = (
                LCB._run(cmd, capture_output=True, text=True, timeout=total_to)
                if use_sandbox_exec
                else subprocess.run(cmd, capture_output=True, text=True, timeout=total_to)
            )
            last = (proc.stdout or "").strip().splitlines()
            if proc.returncode == 0 and last:
                res = json.loads(last[-1])
                return bool(res.get("ok")), str(res.get("reason", "unknown"))
            return False, f"runner_rc_{proc.returncode}:{(proc.stderr or '')[:120]}"
        except subprocess.TimeoutExpired:
            return False, "total_timeout"
        except Exception as exc:
            return False, f"runner_exc:{type(exc).__name__}"


def summarize_subset(rows: list[dict[str, Any]], ids: set[str] | None = None) -> dict[str, Any]:
    sub = [r for r in rows if ids is None or str(r["question_id"]) in ids]
    n = len(sub)
    if n == 0:
        return {"n": 0}
    n_pass = sum(1 for r in sub if r["passed"])
    n_len = sum(1 for r in sub if r["passed_lenient"])
    caps = sum(1 for r in sub if r.get("cap_hit"))
    empties = sum(1 for r in sub if r.get("empty_answer"))
    toks = [int(r.get("completion_tokens") or 0) for r in sub]
    ptoks = [int(r.get("completion_tokens") or 0) for r in sub if r["passed"]]
    walls = [float(r.get("wall_s") or 0.0) for r in sub]
    return {
        "n": n,
        "pass": n_pass,
        "pass_lenient": n_len,
        "pass_at_1": round(n_pass / n, 4),
        "pass_pct": round(100.0 * n_pass / n, 1),
        "cap_hits": caps,
        "empty_answers": empties,
        "total_tokens": sum(toks),
        "mean_tokens": round(statistics.mean(toks), 1),
        "median_tokens": round(statistics.median(toks), 1),
        "mean_tokens_passed": round(statistics.mean(ptoks), 1) if ptoks else 0.0,
        "sum_req_wall_s": round(sum(walls), 1),
        "single_seq_tok_per_s": round(sum(toks) / max(1e-6, sum(walls)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="Result dir containing results.jsonl")
    ap.add_argument("--problems", default=str(BENCH_DIR / "problems_lcb60_plus.jsonl"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--per-case-s", type=float, default=10.0)
    ap.add_argument("--no-nested-sandbox", action="store_true", help="Skip nested sandbox-exec when already running inside an OS sandbox")
    args = ap.parse_args()

    res_dir = Path(args.dir)
    raw_path = res_dir / "results.jsonl"
    raw_bytes = raw_path.read_bytes()
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    raw_rows = [json.loads(ln) for ln in raw_bytes.decode("utf-8").splitlines() if ln.strip()]

    probs = {}
    for ln in Path(args.problems).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            it = json.loads(ln)
            probs[str(it["question_id"])] = it

    t0 = time.perf_counter()
    use_sbx = not args.no_nested_sandbox

    def _work(r: dict[str, Any]) -> dict[str, Any]:
        qid = str(r["question_id"])
        item = probs[qid]
        code = LCB.extract_code(r.get("content") or "", thinking=False)
        ok, reason = grade_one_batched(item, code, per_case_s=args.per_case_s, use_sandbox_exec=use_sbx)
        ok_len = ok
        len_src = "content" if code is not None else None
        if code is None:
            lcode = LCB.lenient_code(r.get("reasoning") or "")
            if lcode is not None:
                ok_len, _ = grade_one_batched(item, lcode, per_case_s=args.per_case_s, use_sandbox_exec=use_sbx)
                len_src = "reasoning"
        out = dict(r)
        out["raw_passed_before_regrade"] = bool(r.get("passed"))
        out["passed"] = bool(ok)
        out["passed_lenient"] = bool(ok_len)
        out["lenient_source"] = len_src
        out["regrade_reason"] = reason
        return out

    regraded_by_qid: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_work, r): str(r["question_id"]) for r in raw_rows}
        for fut in as_completed(futs):
            row = fut.result()
            regraded_by_qid[str(row["question_id"])] = row

    regraded = [regraded_by_qid[str(r["question_id"])] for r in raw_rows]
    out_jsonl = res_dir / "results.regraded.jsonl"
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in regraded) + "\n", encoding="utf-8")

    subsets = {}
    for name in ("lcb53", "hard45", "hard20_disjoint", "all33", "lcb20", "r13", "smoke4"):
        fp = BENCH_DIR / f"{name}.txt"
        if fp.is_file():
            ids = {ln.strip() for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()}
            subsets[name] = summarize_subset(regraded, ids)

    failed = [
        {"question_id": r["question_id"], "platform": r.get("platform"), "difficulty": r.get("difficulty"),
         "cap_hit": r.get("cap_hit"), "completion_tokens": r.get("completion_tokens"), "regrade_reason": r["regrade_reason"]}
        for r in regraded if not r["passed"]
    ]
    summary = {
        "arm": regraded[0].get("arm") if regraded else "",
        "raw_results_sha256": raw_sha,
        "regrade_method": "single_sandbox_batched_stdin_exact_lcb_eval",
        "per_case_timeout_s": args.per_case_s,
        "regrade_wall_s": round(time.perf_counter() - t0, 1),
        "raw_passed_before_regrade": sum(1 for r in regraded if r["raw_passed_before_regrade"]),
        "overall": summarize_subset(regraded, None),
        "subsets": subsets,
        "failed_items": failed,
    }
    out_sum = res_dir / "summary.regraded.json"
    out_sum.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
