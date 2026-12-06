#!/usr/bin/env python3
"""Strict local execution verifiers for C++20 (ASan+UBSan), Rust (rustc --test -D warnings), and TypeScript (Node 22).

License: MIT.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import time
from typing import Any


def _extract_block(text: str, langs: tuple[str, ...]) -> str | None:
    if not text:
        return None
    pat = "|".join(re.escape(x) for x in langs)
    blocks = re.findall(rf"```(?:{pat})\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    blocks = re.findall(r"```\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        return blocks[-1].strip()
    return None


def verify_cpp20_task(
    task: dict[str, Any],
    content: str,
    *,
    compile_timeout_s: float = 15.0,
    run_timeout_s: float = 10.0,
    raw_code: bool = False,
) -> tuple[bool, str, float]:
    """Header-only or TU C++20 verification under -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined."""
    code = content if raw_code else _extract_block(content, ("cpp", "c++", "cc", "cxx", "hpp", "h"))
    if not code or len(code.strip()) < 20:
        return False, "no_cpp_code", 999.0
    if re.search(r"\bint\s+main\s*\(", code):
        return False, "contains_main", 999.0

    with tempfile.TemporaryDirectory(prefix="v3_cpp20_") as td:
        sol_p = os.path.join(td, "solution.hpp")
        har_p = os.path.join(td, "harness.cpp")
        bin_p = os.path.join(td, "test_bin")
        with open(sol_p, "w", encoding="utf-8") as f:
            f.write("#pragma once\n" + code + "\n")
        with open(har_p, "w", encoding="utf-8") as f:
            f.write(task["harness_code"])

        cmd = [
            "clang++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            "-pthread",
            "-I", td,
            har_p,
            "-o", bin_p,
        ]
        try:
            comp = subprocess.run(cmd, capture_output=True, text=True, timeout=compile_timeout_s)
        except subprocess.TimeoutExpired:
            return False, "compile_timeout", 999.0
        if comp.returncode != 0:
            err = (comp.stderr or comp.stdout or "").strip().splitlines()
            return False, f"compile_err: {' | '.join(err[:3])[:220]}", 999.0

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
            return False, f"run_fail(rc={run.returncode}): {' | '.join(err[:3])[:220]}", dt
        if "PASS" not in (run.stdout or ""):
            return False, "missing_pass_marker", dt
        return True, "ok", dt


def verify_rust_task(
    task: dict[str, Any],
    content: str,
    *,
    compile_timeout_s: float = 20.0,
    run_timeout_s: float = 10.0,
    raw_code: bool = False,
) -> tuple[bool, str, float]:
    """Rust 2021 verification under `rustc --edition=2021 --test -O -D warnings`."""
    code = content if raw_code else _extract_block(content, ("rust", "rs"))
    if not code or len(code.strip()) < 20:
        return False, "no_rust_code", 999.0
    if re.search(r"\bfn\s+main\s*\(", code):
        return False, "contains_main", 999.0
    if task.get("forbid_unsafe", True) and re.search(r"\bunsafe\b", code):
        return False, "unsafe_forbidden", 999.0

    with tempfile.TemporaryDirectory(prefix="v3_rust_") as td:
        src_p = os.path.join(td, "lib.rs")
        bin_p = os.path.join(td, "test_bin")
        combined = (
            code
            + "\n\n#[cfg(test)]\nmod __v3_harness {\n    use super::*;\n"
            + task["harness_code"]
            + "\n}\n"
        )
        with open(src_p, "w", encoding="utf-8") as f:
            f.write(combined)

        cmd = [
            "rustc",
            "--edition=2021",
            "--test",
            "-O",
            "-D", "warnings",
            src_p,
            "-o", bin_p,
        ]
        try:
            comp = subprocess.run(cmd, capture_output=True, text=True, timeout=compile_timeout_s)
        except subprocess.TimeoutExpired:
            return False, "compile_timeout", 999.0
        if comp.returncode != 0:
            err = (comp.stderr or comp.stdout or "").strip().splitlines()
            return False, f"compile_err: {' | '.join(err[:3])[:220]}", 999.0

        t0 = time.perf_counter()
        try:
            run = subprocess.run([bin_p, "--nocapture"], capture_output=True, text=True, timeout=run_timeout_s)
        except subprocess.TimeoutExpired:
            return False, "run_timeout", 999.0
        dt = time.perf_counter() - t0
        if run.returncode != 0:
            err = (run.stderr or run.stdout or "").strip().splitlines()
            return False, f"run_fail(rc={run.returncode}): {' | '.join(err[:3])[:220]}", dt
        if "test result: ok." not in (run.stdout or ""):
            return False, "missing_ok_marker", dt
        return True, "ok", dt


def verify_ts_task(
    task: dict[str, Any],
    content: str,
    *,
    run_timeout_s: float = 10.0,
    raw_code: bool = False,
) -> tuple[bool, str, float]:
    """TypeScript verification executed natively via Node v22 (`node harness.mts`)."""
    code = content if raw_code else _extract_block(content, ("typescript", "ts", "mts"))
    if not code or len(code.strip()) < 20:
        return False, "no_ts_code", 999.0

    with tempfile.TemporaryDirectory(prefix="v3_ts_") as td:
        sol_p = os.path.join(td, "solution.mts")
        har_p = os.path.join(td, "harness.mts")
        with open(sol_p, "w", encoding="utf-8") as f:
            f.write(code + "\n")
        with open(har_p, "w", encoding="utf-8") as f:
            f.write(task["harness_code"] + "\n")

        t0 = time.perf_counter()
        try:
            run = subprocess.run(["node", har_p], capture_output=True, text=True, timeout=run_timeout_s)
        except subprocess.TimeoutExpired:
            return False, "run_timeout", 999.0
        dt = time.perf_counter() - t0
        if run.returncode != 0:
            err = (run.stderr or run.stdout or "").strip().splitlines()
            return False, f"run_fail(rc={run.returncode}): {' | '.join(err[:3])[:220]}", dt
        if "PASS" not in (run.stdout or ""):
            return False, "missing_pass_marker", dt
        return True, "ok", dt


def verify_multilang_task(task: dict[str, Any], content: str, *, raw_code: bool = False) -> tuple[bool, str, float]:
    kind = task["kind"]
    if kind == "cpp20":
        return verify_cpp20_task(task, content, raw_code=raw_code)
    if kind == "rust":
        return verify_rust_task(task, content, raw_code=raw_code)
    if kind == "ts":
        return verify_ts_task(task, content, raw_code=raw_code)
    return False, f"unknown_multilang_kind:{kind}", 999.0
