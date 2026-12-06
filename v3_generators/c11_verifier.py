#!/usr/bin/env python3
"""Strict C11 (-std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined) verifier for v3 C11 systems tasks.

License: MIT.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import time
from typing import Any


def extract_c_code(text: str) -> str | None:
    """Extract the last ```c ... ``` fenced block from model output."""
    if not text:
        return None
    blocks = re.findall(r"```(?:c11|c|h)\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    blocks = re.findall(r"```\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        return blocks[-1].strip()
    return None


def _prepare_sol(code: str) -> str:
    # Ensure api.h is included if the model didn't explicitly include it
    if '#include "api.h"' not in code and "#include 'api.h'" not in code:
        code = '#include "api.h"\n' + code
    return code + "\n"


def verify_c11_task(
    task: dict[str, Any],
    content: str,
    *,
    compile_timeout_s: float = 12.0,
    run_timeout_s: float = 8.0,
    raw_code: bool = False,
) -> tuple[bool, str, float]:
    """Compile and execute a candidate C11 solution against task['api_h'] and task['harness_c'].

    Returns (ok, status_msg, run_elapsed_s).
    """
    code = content if raw_code else extract_c_code(content)
    if not code or len(code.strip()) < 20:
        return False, "no_c_code", 999.0
    # Reject accidental main() definitions cleanly before clang complains
    if re.search(r"\bint\s+main\s*\(", code):
        return False, "contains_main", 999.0

    with tempfile.TemporaryDirectory(prefix="v3_c11_") as td:
        api_p = os.path.join(td, "api.h")
        sol_p = os.path.join(td, "sol.c")
        har_p = os.path.join(td, "harness.c")
        bin_p = os.path.join(td, "test_bin")

        with open(api_p, "w", encoding="utf-8") as f:
            f.write(task["api_h"])
        with open(sol_p, "w", encoding="utf-8") as f:
            f.write(_prepare_sol(code))
        with open(har_p, "w", encoding="utf-8") as f:
            f.write(task["harness_c"])

        cmd = [
            "clang",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            "-I", td,
            sol_p,
            har_p,
            "-o", bin_p,
            "-lm",
        ]
        try:
            comp = subprocess.run(cmd, capture_output=True, text=True, timeout=compile_timeout_s)
        except subprocess.TimeoutExpired:
            return False, "compile_timeout", 999.0
        if comp.returncode != 0:
            err = (comp.stderr or comp.stdout or "").strip().splitlines()
            short = " | ".join(err[:3])[:220]
            return False, f"compile_err: {short}", 999.0

        env = dict(os.environ)
        env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
        env["ASAN_OPTIONS"] = "halt_on_error=1:abort_on_error=1"

        t0 = time.perf_counter()
        try:
            run = subprocess.run([bin_p], capture_output=True, text=True, timeout=run_timeout_s, env=env)
        except subprocess.TimeoutExpired:
            return False, "run_timeout", 999.0
        dt = time.perf_counter() - t0
        if run.returncode != 0:
            err = (run.stderr or run.stdout or "").strip().splitlines()
            short = " | ".join(err[:3])[:220]
            return False, f"run_fail(rc={run.returncode}): {short}", dt
        if "PASS" not in (run.stdout or ""):
            return False, "missing_pass_marker", dt
        return True, "ok", dt
