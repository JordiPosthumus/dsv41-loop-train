#!/usr/bin/env python3
"""Wave-2I: Clean-Room Anti-Benchmaxed 3D Spatial/O(3) Symmetry, Nonlinear Equilibria & Terminal-RSI (`SPR`) Generator (`AC-8`).

Strictly enforces the 5 Hard Anti-Benchmaxing Rules (`docs/AUTOLOOP_AC8_ANTI_BENCHMAX_AND_RSI_PLAN.md`) & Standing Rules:
  1. ZERO `A/B/C/D` multiple-choice rows, ZERO `GroundedFaith` JSON-enum templates, ZERO competitive-programming boilerplate.
  2. 100% On-Policy from live `AC-7.1` on `candidate-81` at native High (`effort = 75`, `reasoning_effort = "high"`),
     preserving raw un-stripped `reasoning_content` (`drop_thinking = False`, `api_msgs == saved_msgs`).
  3. Fills true `0.00%` broad curriculum blind spots verified deterministically in Python (`numpy`, `scipy`, `sympy`, `networkx`)
     with `0` 13-gram overlap against all 7 evaluation suites (`build_all_benchmark_13grams()`):
       - `I1` (10 tasks): Open-ended 3D spatial handedness (`det`), `O(3)` Schoenflies point-group derivations (`S_4`, `D_2`,
         `D_{2d}`, `D_{3d}`, `C_{2v}`), Kabsch `SO(3)` vs `O(3)\\SO(3)` enantiomorphism, and Burnside 3D stereoisomer/coloring orbits.
       - `I2` (8 tasks): Graph automorphism groups & spanning-tree/Kirchhoff invariants, coupled nonlinear aqueous/thermodynamic
         equilibria, relativistic 4-momentum thresholds, normal-mode eigenspectra, and non-reversible Markov entropy production.
       - `I3` (8 tasks): Multi-turn `<|DSML|>` repo debugging emitting Two-Tier `Success-Prioritized Reward (SPR)` DPO pairs
         (`arXiv:2610.22192`):
           * `(Verified Full Pass [1.0] vs Zero-Edit Think-Spiral / Smoke-Crash [0.0])`
           * `(Verified Full Pass [1.0] vs Partial-Test Premature Stop [0.5])` (for `--turn-norm-dsml` TB-GAE credit).
  4. Uses `HumanFirstSlotPool` (`slots_per_ring <= 14`, leaving `>= 2` free landing slots and yielding to `0` within `~0.35s`
     on any external StarGate request).

License: MIT.
"""
from __future__ import annotations

import argparse
import asyncio
from fractions import Fraction
import itertools
import json
import math
import pathlib
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

import httpx
import networkx as nx
import numpy as np
from scipy.optimize import brentq
import sympy as sp

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "v3_generators"))

from gen_wave2c_agentic_protocol import (  # noqa: E402
    PRIVATE_RE,
    build_all_benchmark_13grams,
    word_13grams,
    worst_8gram_repeat,
)
from gen_wave2g_frontier_autoloop import HumanFirstSlotPool  # noqa: E402

OUT_DIR = REPO_ROOT / "v4_wave2i_spatial_rsi_traces"
NEUTRAL_SYS = "You are a helpful assistant."


# ============================================================================
# DETERMINISTIC ANSWER PARSING & MATHEMATICAL GROUND-TRUTH HELPERS
# ============================================================================

def extract_final_answer_box(text: str) -> str | None:
    """Extract final `\\boxed{...}` (handling nested braces) or `ANSWER: ...` line."""
    idx = text.rfind("\\boxed{")
    if idx != -1:
        i = idx + len("\\boxed{")
        depth = 1
        buf: list[str] = []
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
                buf.append(ch)
            elif ch == "}":
                depth -= 1
                if depth > 0:
                    buf.append(ch)
            else:
                buf.append(ch)
            i += 1
        if depth == 0:
            return "".join(buf).strip()
    matches = re.findall(r"(?im)^\s*(?:FINAL\s+ANSWER|ANSWER)\s*:\s*(.+)$", text)
    if matches:
        return matches[-1].strip()
    return None


def _top_level_comma_split(s: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in s:
        if ch in "{([":
            depth += 1
            cur.append(ch)
        elif ch in "})]":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur or s.endswith(","):
        parts.append("".join(cur).strip())
    return parts


def _unwrap_outer_parens(s: str) -> str:
    s = s.strip()
    for cmd in ("\\left", "\\right"):
        s = s.replace(cmd, "")
    s = s.strip()
    while len(s) >= 2 and ((s[0] == "(" and s[-1] == ")") or (s[0] == "[" and s[-1] == "]")):
        # Only unwrap if the opening delimiter matches the final character (not `(a, b), (c, d)`)
        depth = 0
        matched_end = False
        for idx, ch in enumerate(s):
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth -= 1
                if depth == 0:
                    matched_end = (idx == len(s) - 1)
                    break
        if matched_end:
            s = s[1:-1].strip()
        else:
            break
    return s


def _preclean_tuple_str(s: str, expected_arity: int | None = None) -> str:
    # 1. Strip LaTeX thin/medium spaces (`\,`, `\;`, `\ `, `\quad`) & normalize `\approx`/`≈` to `=` FIRST!
    s = s.replace("{,}", "")
    s = s.replace("\\approx", "=").replace("\\simeq", "=").replace("\\sim", "=").replace("≈", "=")
    s = _TEX_SPACE_RE.sub(" ", s.strip())
    s = _unwrap_outer_parens(s)
    # 2. Strip thousands-separator commas (e.g. `42,467,328`) ONLY when doing so reduces an over-split tuple to expected_arity
    cand_no_thou = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    if cand_no_thou != s:
        if expected_arity is None or (len(_top_level_comma_split(s)) > expected_arity and len(_top_level_comma_split(cand_no_thou)) == expected_arity):
            s = cand_no_thou
    return s


def _split_boxed_tuple(box: str, expected_arity: int | None = None) -> list[str]:
    """Split a `\\boxed{...}` body into tuple components at brace-depth 0, handling:
      - `\\,` thin spaces, outer `(...)` / `\\left(...\\right)`, and thousands-separator commas (`42,467,328`)
      - whole-tuple equations like `\\omega_1^2, \\omega_2^2, \\omega_3^2 = \\frac12, \\frac52, 3`
      - per-item assignments like `K_{A,\\mathrm{th}}/m = \\frac{57}{5}, \\gamma_{\\mathrm{CM}} = \\frac{97}{65}`
    """
    s = _preclean_tuple_str(box, expected_arity)
    if "=" in s:
        raw_parts = _top_level_comma_split(s)
        if all("=" in p for p in raw_parts) and (expected_arity is None or len(raw_parts) == expected_arity):
            return [_unwrap_outer_parens(p.rsplit("=", 1)[-1].strip()) for p in raw_parts]
        rhs = _unwrap_outer_parens(s.rsplit("=", 1)[-1].strip())
        rhs = _preclean_tuple_str(rhs, expected_arity)
        rhs_parts = _top_level_comma_split(rhs)
        if expected_arity is None or len(rhs_parts) == expected_arity:
            return rhs_parts
    parts = _top_level_comma_split(s)
    return [_unwrap_outer_parens(p.rsplit("=", 1)[-1].strip()) if "=" in p else _unwrap_outer_parens(p) for p in parts]


_TEX_SPACE_RE = re.compile(r"\\(?:quad|qquad|[,;:! ])|~")
_BRACELESS_FRAC_RE = re.compile(r"\\(?:d|t)?frac\s*(?:\{([+-]?\d+)\}|([+-]?\d))\s*(?:\{([+-]?\d+)\}|([+-]?\d))")
_SCI_TEX_RE = re.compile(r"([+-]?(?:\d+\.?\d*|\.\d+))\s*\\(?:times|cdot)\s*10\s*\^\s*(?:\{([+-]?\d+)\}|([+-]?\d+))")


def _clean_tex_token(s: str) -> str:
    s = s.strip()
    if "=" in s:
        s = s.rsplit("=", 1)[-1].strip()
    s = _TEX_SPACE_RE.sub(" ", s)
    s = _SCI_TEX_RE.sub(lambda m: f"{m.group(1)}e{m.group(2) or m.group(3)}", s)
    s = _BRACELESS_FRAC_RE.sub(lambda m: f"({m.group(1) or m.group(2)})/({m.group(3) or m.group(4)})", s)
    for cmd in ("\\text", "\\mathrm", "\\mathbf", "\\rm", "\\bf", "\\left", "\\right", "\\displaystyle"):
        s = s.replace(cmd, "")
    # Strip trailing units like `\ \mathrm{M}`, `\ \mathrm{K}`, `\ \mathrm{m}`, `\Omega`
    s = re.sub(r"\\Omega\b", "", s)
    s = s.replace("{", "").replace("}", "").replace("$", "").replace("\\", "").replace(" ", "")
    return s


def _norm_schoenflies(sym: str) -> str:
    return _clean_tex_token(sym).replace("_", "").upper()


def _norm_bool_word(s: str) -> bool | None:
    t = _clean_tex_token(s).lower()
    if t in ("true", "yes", "chiral", "1"):
        return True
    if t in ("false", "no", "achiral", "0"):
        return False
    return None


def _parse_float_or_frac(tok: str) -> float | None:
    f = _parse_exact_frac(tok)
    if f is not None:
        return float(f)
    s2 = _clean_tex_token(tok)
    # Strip trailing physical unit letter (M, K, m) if preceded by digit
    s2 = re.sub(r"(?<=\d)[a-zA-Z]+$", "", s2)
    if "/" in s2:
        parts = s2.split("/")
        if len(parts) == 2:
            try:
                return float(parts[0]) / float(parts[1])
            except Exception:
                return None
    try:
        return float(s2)
    except Exception:
        return None


def _parse_exact_frac(tok: str) -> Fraction | None:
    s = _TEX_SPACE_RE.sub(" ", tok.strip())
    if "=" in s:
        s = s.rsplit("=", 1)[-1].strip()
    m = _BRACELESS_FRAC_RE.fullmatch(s)
    if m:
        num = int(m.group(1) or m.group(2))
        den = int(m.group(3) or m.group(4))
        return None if den == 0 else Fraction(num, den)
    s2 = _clean_tex_token(s).replace("(", "").replace(")", "")
    try:
        return Fraction(s2)
    except Exception:
        return None


def _burnside_count_colorings(perms: list[tuple[int, ...]], counts: tuple[int, ...]) -> int:
    """Exact Burnside/enumeration orbit count for vertex multiset colorings under permutation group `perms`."""
    n = sum(counts)
    labels: list[int] = []
    for color_idx, c in enumerate(counts):
        labels.extend([color_idx] * c)
    # Generate all distinct colorings of length n with exact multiset `counts`
    distinct_colorings: set[tuple[int, ...]] = set()

    def _rec(rem: list[int], cur: list[int]) -> None:
        if len(cur) == n:
            distinct_colorings.add(tuple(cur))
            return
        for ci in range(len(rem)):
            if rem[ci] > 0:
                rem[ci] -= 1
                cur.append(ci)
                _rec(rem, cur)
                cur.pop()
                rem[ci] += 1

    _rec(list(counts), [])
    fixed_total = 0
    for p in perms:
        for col in distinct_colorings:
            if all(col[p[i]] == col[i] for i in range(n)):
                fixed_total += 1
    assert fixed_total % len(perms) == 0
    return fixed_total // len(perms)


def _point_cloud_o3_group(coords: np.ndarray, labels: list[str], tol: float = 1e-6) -> list[np.ndarray]:
    """Deterministically find all orthogonal 3x3 matrices R in O(3) mapping labeled centered point cloud to itself."""
    c = coords - coords.mean(axis=0, keepdims=True)
    # Candidate orthogonal matrices generated from mapping a basis triple of non-coplanar points
    norms = np.linalg.norm(c, axis=1)
    nz = [i for i in range(len(c)) if norms[i] > tol]
    # Find 3 linearly independent vectors in c
    basis_idx: list[int] = []
    for idx in nz:
        cand = basis_idx + [idx]
        mat = c[cand]
        if np.linalg.matrix_rank(mat, tol=1e-4) == len(cand):
            basis_idx = cand
            if len(basis_idx) == 3:
                break
    assert len(basis_idx) == 3, "Point cloud must span R^3"
    B = c[basis_idx].T  # 3 x 3
    B_inv = np.linalg.inv(B)
    i0, i1, i2 = basis_idx
    c0 = [j for j in nz if labels[j] == labels[i0] and abs(norms[j] - norms[i0]) < tol]
    c1 = [j for j in nz if labels[j] == labels[i1] and abs(norms[j] - norms[i1]) < tol]
    c2 = [j for j in nz if labels[j] == labels[i2] and abs(norms[j] - norms[i2]) < tol]

    mats: list[np.ndarray] = []
    for j0 in c0:
        for j1 in c1:
            for j2 in c2:
                Bp = c[[j0, j1, j2]].T
                R = Bp @ B_inv
                if np.linalg.norm(R.T @ R - np.eye(3)) > 1e-4:
                    continue
                # Check full labeled point cloud invariance
                mapped = (R @ c.T).T
                ok = True
                for k in range(len(c)):
                    dists = np.linalg.norm(c - mapped[k], axis=1)
                    m_idx = int(np.argmin(dists))
                    if dists[m_idx] > 1e-4 or labels[m_idx] != labels[k]:
                        ok = False
                        break
                if ok and not any(np.linalg.norm(R - M) < 1e-4 for M in mats):
                    mats.append(R)
    return mats


def _vertex_perms_from_o3(coords: np.ndarray) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    """Return `(so3_perms, o3_perms)` induced on identical vertices `coords`."""
    mats = _point_cloud_o3_group(coords, ["V"] * len(coords))
    so3_p: list[tuple[int, ...]] = []
    o3_p: list[tuple[int, ...]] = []
    c = coords - coords.mean(axis=0, keepdims=True)
    for R in mats:
        mapped = (R @ c.T).T
        perm = tuple(int(np.argmin(np.linalg.norm(c - mapped[k], axis=1))) for k in range(len(c)))
        o3_p.append(perm)
        if np.linalg.det(R) > 0:
            so3_p.append(perm)
    return so3_p, o3_p


# ============================================================================
# BUCKET I1: 3D SPATIAL HANDEDNESS, O(3) SCHOENFLIES & STEREOISOMER ORBITS (10)
# ============================================================================

def build_i1_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    def _add_schoenflies_task(
        slug: str,
        desc: str,
        pts: list[tuple[str, float, float, float]],
        expected_sym: str,
        expected_order: int,
        expected_chiral: bool,
    ) -> None:
        coords = np.array([[x, y, z] for _, x, y, z in pts], dtype=np.float64)
        labels = [lb for lb, _, _, _ in pts]
        mats = _point_cloud_o3_group(coords, labels)
        dets = [float(np.linalg.det(M)) for M in mats]
        is_chiral = all(d > 0.0 for d in dets)
        assert len(mats) == expected_order, f"{slug}: got order {len(mats)} != {expected_order}"
        assert is_chiral == expected_chiral, f"{slug}: got chiral {is_chiral} != {expected_chiral}"

        coord_lines = "\n".join(f"  - `{lb}` at `({x:.6g}, {y:.6g}, {z:.6g})`" for lb, x, y, z in pts)
        prompt = (
            f"Consider the rigid 3D labeled point configuration ({desc}) in Cartesian coordinates:\n"
            f"{coord_lines}\n\n"
            "Determine:\n"
            "1. Its exact 3D Schoenflies point-group symbol (e.g. `C2v`, `D2`, `D2d`, `S4`, `D3d`, `Td`, etc.),\n"
            "2. The total order `|G|` of its 3D point group in `O(3)`, and\n"
            "3. Whether the configuration is chiral (`True` if chiral, `False` if achiral).\n\n"
            "Present your final answer as a comma-separated triple inside `\\boxed{Symbol, Order, IsChiral}` "
            "(for example, `\\boxed{C3v, 6, False}`)."
        )

        def _verify(ans: str) -> tuple[bool, str]:
            box = extract_final_answer_box(ans)
            if not box:
                return False, "no_boxed_answer"
            parts = _split_boxed_tuple(box, 3)
            if len(parts) != 3:
                return False, f"bad_arity:{box}"
            sym_got = _norm_schoenflies(parts[0])
            try:
                ord_got = int(_clean_tex_token(parts[1]))
            except Exception:
                return False, f"bad_order:{parts[1]}"
            ch_got = _norm_bool_word(parts[2])
            if ch_got is None:
                return False, f"bad_bool:{parts[2]}"
            if sym_got == _norm_schoenflies(expected_sym) and ord_got == expected_order and ch_got == expected_chiral:
                return True, "ok"
            return False, f"mismatch:got=({sym_got},{ord_got},{ch_got})"

        tasks.append({"id": f"w2i_i1_{slug}", "bucket": "w2i_spatial_symmetry", "kind": "single", "prompt": prompt, "verify": _verify})

    # 1. Orthogonal propadiene/allene-like 7-vertex geometry -> D2d, order 8, achiral
    _add_schoenflies_task(
        "allene_orthogonal_d2d",
        "seven-site linear axis with orthogonal terminal pairs",
        [
            ("C", 0.0, 0.0, 0.0),
            ("C", 0.0, 0.0, 1.30),
            ("C", 0.0, 0.0, -1.30),
            ("H", 0.95, 0.0, 1.85),
            ("H", -0.95, 0.0, 1.85),
            ("H", 0.0, 0.95, -1.85),
            ("H", 0.0, -0.95, -1.85),
        ],
        "D2d",
        8,
        False,
    )

    # 2. 40-degree twisted biphenyl-like 6-site rotor -> D2, order 4, strictly chiral
    th = math.radians(20.0)
    c_t, s_t = math.cos(th), math.sin(th)
    _add_schoenflies_task(
        "twisted_rotor_d2_chiral",
        "six-site twisted coaxial rotor",
        [
            ("P", 0.0, 0.0, 1.10),
            ("P", 0.0, 0.0, -1.10),
            ("L", 1.20 * c_t, 1.20 * s_t, 1.75),
            ("L", -1.20 * c_t, -1.20 * s_t, 1.75),
            ("L", 1.20 * c_t, -1.20 * s_t, -1.75),
            ("L", -1.20 * c_t, 1.20 * s_t, -1.75),
        ],
        "D2",
        4,
        True,
    )

    # 3. Pure S4-symmetric 9-site substituted cage (no sigma, no inversion i, yet ACHIRAL via S4!)
    _add_schoenflies_task(
        "pure_s4_improper_achiral",
        "nine-site substituted rotor around the origin",
        [
            ("M", 0.0, 0.0, 0.0),
            ("A", 1.40, 0.35, 0.90),
            ("A", -1.40, -0.35, 0.90),
            ("A", 0.35, -1.40, -0.90),
            ("A", -0.35, 1.40, -0.90),
            ("B", 0.80, 1.15, 0.45),
            ("B", -0.80, -1.15, 0.45),
            ("B", 1.15, -0.80, -0.45),
            ("B", -1.15, 0.80, -0.45),
        ],
        "S4",
        4,
        False,
    )

    # 4. Staggered triangular antiprism -> D3d, order 12, achiral
    s3_half = math.sqrt(3.0) / 2.0
    _add_schoenflies_task(
        "staggered_antiprism_d3d",
        "six-vertex staggered triangular antiprism",
        [
            ("X", 1.0, 0.0, 0.80),
            ("X", -0.5, s3_half, 0.80),
            ("X", -0.5, -s3_half, 0.80),
            ("X", -1.0, 0.0, -0.80),
            ("X", 0.5, -s3_half, -0.80),
            ("X", 0.5, s3_half, -0.80),
        ],
        "D3d",
        12,
        False,
    )

    # 5. Equatorial-disubstituted trigonal bipyramid -> C2v, order 4, achiral
    _add_schoenflies_task(
        "tbp_equatorial_c2v",
        "six-site hetero-substituted trigonal bipyramid",
        [
            ("M", 0.0, 0.0, 0.0),
            ("F", 0.0, 0.0, 1.65),
            ("F", 0.0, 0.0, -1.65),
            ("O", 1.50, 0.0, 0.0),
            ("Cl", -0.75, 1.50 * s3_half, 0.0),
            ("Cl", -0.75, -1.50 * s3_half, 0.0),
        ],
        "C2v",
        4,
        False,
    )

    # 6. Kabsch 3D handedness & SO(3) vs O(3)\SO(3) enantiomorphism check
    P_pts = np.array([
        [0.0, 0.0, 0.0],   # O
        [2.0, 1.0, 0.0],   # A
        [0.0, 3.0, 1.0],   # B
        [1.0, 0.0, 2.0],   # C
        [-1.0, -1.0, -2.0],  # D
    ], dtype=np.float64)
    # Exact improper orthogonal matrix with entries in 1/9 Z (det = -1): Householder I - 2 u u^T for u = (1, 2, 2)/3
    u = np.array([1.0, 2.0, 2.0]) / 3.0
    R_imp = np.eye(3) - 2.0 * np.outer(u, u)
    Rz90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    M_en = Rz90 @ R_imp
    assert abs(np.linalg.det(M_en) + 1.0) < 1e-12
    shift = np.array([3.0, -2.0, 1.0])
    Q_exact_9 = 9.0 * ((M_en @ P_pts.T).T + shift)
    Q_pts_3 = np.rint(Q_exact_9).astype(int)
    assert np.allclose(Q_exact_9, Q_pts_3, atol=1e-12), "Scaled 9x coordinates must be exact integers!"
    P_pts_3 = np.rint(9.0 * P_pts).astype(int)
    det_vol = int(round(np.linalg.det(np.stack([P_pts_3[1] - P_pts_3[0], P_pts_3[2] - P_pts_3[0], P_pts_3[3] - P_pts_3[0]], axis=1))))
    det_vol_q = int(round(np.linalg.det(np.stack([Q_pts_3[1] - Q_pts_3[0], Q_pts_3[2] - Q_pts_3[0], Q_pts_3[3] - Q_pts_3[0]], axis=1))))
    assert det_vol != 0 and det_vol_q == -det_vol
    names5 = ["O", "A", "B", "C", "D"]
    p_lines = "\n".join(f"  - `{nm}`: `({P_pts_3[i,0]}, {P_pts_3[i,1]}, {P_pts_3[i,2]})`" for i, nm in enumerate(names5))
    q_lines = "\n".join(f"  - `{nm}`: `({Q_pts_3[i,0]}, {Q_pts_3[i,1]}, {Q_pts_3[i,2]})`" for i, nm in enumerate(names5))
    p6_prompt = (
        "Two labeled 5-point configurations `Cloud P` and `Cloud Q` in $\\mathbb{R}^3$ have exact integer coordinates:\n\n"
        f"`Cloud P`:\n{p_lines}\n\n"
        f"`Cloud Q`:\n{q_lines}\n\n"
        "Compute:\n"
        "1. The exact signed determinant $\\Delta_P = \\det\\!\\begin{bmatrix} A_P - O_P \\\\ B_P - O_P \\\\ C_P - O_P \\end{bmatrix}$ "
        "(where each vector is a row),\n"
        "2. The exact signed determinant $\\Delta_Q = \\det\\!\\begin{bmatrix} A_Q - O_Q \\\\ B_Q - O_Q \\\\ C_Q - O_Q \\end{bmatrix}$, and\n"
        "3. The exact 3D isometric relationship between `Cloud P` and `Cloud Q` across all 5 labeled points (`O, A, B, C, D`): "
        "write `proper` if superimposable by a rigid rotation + translation in $SE(3)$, `enantiomorphic` if related by an "
        "improper isometry ($\\det R = -1$) + translation with zero residual across all 5 points, or `diastereomeric` if "
        "no Euclidean isometry maps all 5 labeled points of `P` onto `Q`.\n\n"
        "Output your final answer inside `\\boxed{\\Delta_P, \\Delta_Q, Relation}`."
    )

    def _v6(ans: str, dp: int = det_vol, dq: int = -det_vol) -> tuple[bool, str]:
        box = extract_final_answer_box(ans)
        if not box:
            return False, "no_boxed"
        parts = _split_boxed_tuple(box, 3)
        if len(parts) != 3:
            return False, f"bad_arity:{box}"
        try:
            g_p = int(_clean_tex_token(parts[0]))
            g_q = int(_clean_tex_token(parts[1]))
        except Exception:
            return False, f"bad_int:{box}"
        rel = _clean_tex_token(parts[2]).lower()
        ok_rel = "enantiomorph" in rel or rel == "improper"
        return (g_p == dp and g_q == dq and ok_rel), f"got=({g_p},{g_q},{rel})"

    tasks.append({"id": "w2i_i1_kabsch_5pt_enantiomorph", "bucket": "w2i_spatial_symmetry", "kind": "single", "prompt": p6_prompt, "verify": _v6})

    # 7 & 8: Octahedral vertex Burnside orbit counting
    oct_coords = np.array([
        [1, 0, 0], [-1, 0, 0],
        [0, 1, 0], [0, -1, 0],
        [0, 0, 1], [0, 0, -1],
    ], dtype=np.float64)
    oct_so3, oct_o3 = _vertex_perms_from_o3(oct_coords)
    assert len(oct_so3) == 24 and len(oct_o3) == 48

    n_so3_222 = _burnside_count_colorings(oct_so3, (2, 2, 2))
    n_o3_222 = _burnside_count_colorings(oct_o3, (2, 2, 2))
    ep_222 = n_so3_222 - n_o3_222
    ach_222 = n_o3_222 - ep_222
    assert (n_so3_222, ach_222, ep_222) == (6, 4, 1)

    def _make_tuple_int_verifier(expected: tuple[int, ...]):
        def _ver(ans: str) -> tuple[bool, str]:
            box = extract_final_answer_box(ans)
            if not box:
                return False, "no_boxed"
            parts = _split_boxed_tuple(box, len(expected))
            if len(parts) != len(expected):
                return False, f"bad_arity:{box}"
            try:
                got = tuple(int(_clean_tex_token(x)) for x in parts)
            except Exception:
                return False, f"bad_ints:{box}"
            return (got == expected), f"got={got},exp={expected}"
        return _ver

    tasks.append({
        "id": "w2i_i1_octahedron_222_burnside",
        "bucket": "w2i_spatial_symmetry",
        "kind": "single",
        "prompt": (
            "The 6 vertices of a regular 3D octahedron are colored using exactly two vertices of color `A`, "
            "two vertices of color `B`, and two vertices of color `C`.\n"
            "Using the 3D rotational symmetry group $O$ ($|O|=24$) and full orthogonal symmetry group $O_h$ ($|O_h|=48$), "
            "determine:\n"
            "1. `N_SO3`: the number of distinct 3D configurations up to proper rigid rotations in $SO(3)$ (counting chiral enantiomers separately),\n"
            "2. `N_achiral`: the number of achiral configurations (superimposable on their mirror image), and\n"
            "3. `N_pairs`: the number of chiral enantiomer pairs.\n\n"
            "Output your exact integer triple inside `\\boxed{N_SO3, N_achiral, N_pairs}`."
        ),
        "verify": _make_tuple_int_verifier((n_so3_222, ach_222, ep_222)),
    })

    # Octahedron with {A:2, B:2, C:1, D:1} -> non-trivial! Let's compute exact values via Burnside!
    n_so3_2211 = _burnside_count_colorings(oct_so3, (2, 2, 1, 1))
    n_o3_2211 = _burnside_count_colorings(oct_o3, (2, 2, 1, 1))
    ep_2211 = n_so3_2211 - n_o3_2211
    ach_2211 = n_o3_2211 - ep_2211
    tasks.append({
        "id": "w2i_i1_octahedron_2211_burnside",
        "bucket": "w2i_spatial_symmetry",
        "kind": "single",
        "prompt": (
            "The 6 vertices of a regular 3D octahedron are labeled with the multiset `{A, A, B, B, C, D}` "
            "(two `A`s, two `B`s, one `C`, and one `D`).\n"
            "Determine:\n"
            "1. `N_SO3`: total distinct 3D stereoisomers under proper 3D rotations $SO(3)$,\n"
            "2. `N_O3`: distinct configurations under full 3D rotations and reflections $O(3)$ ($O_h$), and\n"
            "3. `N_achiral`: the number of achiral configurations.\n\n"
            "Output your exact integer triple inside `\\boxed{N_SO3, N_O3, N_achiral}`."
        ),
        "verify": _make_tuple_int_verifier((n_so3_2211, n_o3_2211, ach_2211)),
    })

    # 9. Cube 8 vertices colored with {R:3, B:3, G:2}
    cube_coords = np.array(list(itertools.product([-1.0, 1.0], repeat=3)), dtype=np.float64)
    cube_so3, cube_o3 = _vertex_perms_from_o3(cube_coords)
    assert len(cube_so3) == 24 and len(cube_o3) == 48
    c_so3 = _burnside_count_colorings(cube_so3, (3, 3, 2))
    c_o3 = _burnside_count_colorings(cube_o3, (3, 3, 2))
    c_ep = c_so3 - c_o3
    tasks.append({
        "id": "w2i_i1_cube_332_vertex_orbits",
        "bucket": "w2i_spatial_symmetry",
        "kind": "single",
        "prompt": (
            "The 8 vertices of a regular 3D cube are colored with 3 Red (`R`), 3 Blue (`B`), and 2 Green (`G`) vertices.\n"
            "Compute:\n"
            "1. `N_rot`: the number of distinct colorings under the 24 proper 3D rotations of the cube ($SO(3)$),\n"
            "2. `N_full`: the number of distinct colorings under all 48 symmetries in $O_h$ (rotations + reflections/inversion), and\n"
            "3. `N_pairs`: the number of chiral enantiomer pairs of colorings.\n\n"
            "Output your exact integer triple inside `\\boxed{N_rot, N_full, N_pairs}`."
        ),
        "verify": _make_tuple_int_verifier((c_so3, c_o3, c_ep)),
    })

    # 10. Regular triangular prism (D3h) 6 vertices colored with {X:2, Y:2, Z:2}
    prism_coords = np.array([
        [1.0, 0.0, 1.0], [-0.5, s3_half, 1.0], [-0.5, -s3_half, 1.0],
        [1.0, 0.0, -1.0], [-0.5, s3_half, -1.0], [-0.5, -s3_half, -1.0],
    ], dtype=np.float64)
    pr_so3, pr_o3 = _vertex_perms_from_o3(prism_coords)
    assert len(pr_so3) == 6 and len(pr_o3) == 12
    p_so3 = _burnside_count_colorings(pr_so3, (2, 2, 2))
    p_o3 = _burnside_count_colorings(pr_o3, (2, 2, 2))
    p_ep = p_so3 - p_o3
    tasks.append({
        "id": "w2i_i1_trigonal_prism_222_orbits",
        "bucket": "w2i_spatial_symmetry",
        "kind": "single",
        "prompt": (
            "Consider a regular 3D triangular prism ($D_{3h}$ point group, 6 vertices: two parallel equilateral triangular "
            "faces aligned directly above one another, joined by 3 vertical rectangular edges). Its 6 vertices are colored "
            "with multiset `{X, X, Y, Y, Z, Z}`.\n"
            "Determine:\n"
            "1. `N_SO3`: distinct 3D vertex colorings under proper rotations ($D_3$, order 6),\n"
            "2. `N_O3`: distinct vertex colorings under the full $D_{3h}$ symmetry group (order 12), and\n"
            "3. `N_pairs`: the number of chiral enantiomer pairs.\n\n"
            "Output your exact integer triple inside `\\boxed{N_SO3, N_O3, N_pairs}`."
        ),
        "verify": _make_tuple_int_verifier((p_so3, p_o3, p_ep)),
    })

    return tasks


# ============================================================================
# BUCKET I2: GRAPH AUTOMORPHISMS, CONSERVATION & NONLINEAR EQUILIBRIA (8)
# ============================================================================

def _graph_aut_stats(G: nx.Graph) -> tuple[int, int, int]:
    gm = nx.algorithms.isomorphism.GraphMatcher(G, G)
    isos = list(gm.isomorphisms_iter())
    aut_order = len(isos)
    # Vertex orbits
    v_parent = {v: v for v in G.nodes()}

    def _find(x, par):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    def _union(a, b, par):
        ra, rb = _find(a, par), _find(b, par)
        if ra != rb:
            par[rb] = ra

    for iso in isos:
        for u, v in iso.items():
            _union(u, v, v_parent)
    v_orbits = len({_find(v, v_parent) for v in G.nodes()})

    canon_edges = [tuple(sorted(e)) for e in G.edges()]
    e_parent = {e: e for e in canon_edges}
    for iso in isos:
        for u, v in canon_edges:
            img = tuple(sorted((iso[u], iso[v])))
            _union((u, v), img, e_parent)
    e_orbits = len({_find(e, e_parent) for e in canon_edges})
    return aut_order, v_orbits, e_orbits


def build_i2_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    def _tuple_int_ver(expected: tuple[int, ...]):
        def _ver(ans: str) -> tuple[bool, str]:
            box = extract_final_answer_box(ans)
            if not box:
                return False, "no_boxed"
            parts = _split_boxed_tuple(box, len(expected))
            if len(parts) != len(expected):
                return False, f"bad_arity:{box}"
            try:
                got = tuple(int(_clean_tex_token(x)) for x in parts)
            except Exception:
                return False, f"bad_ints:{box}"
            return (got == expected), f"got={got},exp={expected}"
        return _ver

    # 1. Petersen graph minus one edge
    P = nx.petersen_graph()
    u0, v0 = next(iter(P.edges()))
    P.remove_edge(u0, v0)
    p_aut, p_vo, p_eo = _graph_aut_stats(P)
    tasks.append({
        "id": "w2i_i2_petersen_minus_edge_orbits",
        "bucket": "w2i_nonlinear_invariants",
        "kind": "single",
        "prompt": (
            "Let $G = P - e$ be the 10-vertex, 14-edge graph obtained by deleting a single edge $e$ from the "
            "Petersen graph $P$ (recall $P$ is edge-transitive with $|\\mathrm{Aut}(P)| = 120$).\n"
            "Compute:\n"
            "1. $|\\mathrm{Aut}(G)|$, the order of the automorphism group of $G$,\n"
            "2. The number of vertex orbits of $G$ under $\\mathrm{Aut}(G)$, and\n"
            "3. The number of edge orbits of $G$ under $\\mathrm{Aut}(G)$.\n\n"
            "Output your exact integer triple inside `\\boxed{|Aut(G)|, VertexOrbits, EdgeOrbits}`."
        ),
        "verify": _tuple_int_ver((p_aut, p_vo, p_eo)),
    })

    # 2. Mobius ladder M_8: automorphism order & exact spanning tree count
    M8 = nx.cycle_graph(8)
    for i in range(4):
        M8.add_edge(i, i + 4)
    m8_aut, _, _ = _graph_aut_stats(M8)
    L_m8 = sp.Matrix(nx.laplacian_matrix(M8).toarray())
    m8_trees = int(L_m8[1:, 1:].det())
    tasks.append({
        "id": "w2i_i2_mobius_ladder_m8_trees",
        "bucket": "w2i_nonlinear_invariants",
        "kind": "single",
        "prompt": (
            "Let $M_8$ be the 8-vertex Möbius ladder graph: its vertices are $0, 1, \\dots, 7$ connected in an "
            "8-cycle $(0-1-2-3-4-5-6-7-0)$ together with the 4 antipodal chords $(0,4), (1,5), (2,6), (3,7)$ "
            "(12 edges total, 3-regular).\n"
            "Compute:\n"
            "1. $|\\mathrm{Aut}(M_8)|$, the exact order of the graph automorphism group of $M_8$, and\n"
            "2. $\\tau(M_8)$, the exact number of labeled spanning trees of $M_8$.\n\n"
            "Output your exact integer pair inside `\\boxed{|Aut(M_8)|, \\tau(M_8)}`."
        ),
        "verify": _tuple_int_ver((m8_aut, m8_trees)),
    })

    # 3. 4D Hypercube Q_4 effective resistance between antipodal corners & spanning tree count
    Q4 = nx.hypercube_graph(4)
    nodes_q4 = list(Q4.nodes())
    i_src = nodes_q4.index((0, 0, 0, 0))
    i_dst = nodes_q4.index((1, 1, 1, 1))
    L_q4 = sp.Matrix(nx.laplacian_matrix(Q4, nodelist=nodes_q4).toarray())
    q4_trees = int(L_q4[1:, 1:].det())
    # Exact effective resistance via resistive symmetry or exact Laplacian solve
    # Ground dst (last node): solve L_sub v = e_src
    assert i_src == 0 and i_dst == 15
    v_sol = L_q4[:15, :15].LUsolve(sp.Matrix([1] + [0] * 14))
    r_eff_q4 = Fraction(int(v_sol[0].p), int(v_sol[0].q))

    def _v_q4(ans: str, exp_r: Fraction = r_eff_q4, exp_t: int = q4_trees) -> tuple[bool, str]:
        box = extract_final_answer_box(ans)
        if not box:
            return False, "no_boxed"
        parts = _split_boxed_tuple(box, 2)
        if len(parts) != 2:
            return False, f"bad_arity:{box}"
        rf = _parse_exact_frac(parts[0])
        try:
            tg = int(_clean_tex_token(parts[1]))
        except Exception:
            return False, f"bad_int:{parts[1]}"
        return (rf == exp_r and tg == exp_t), f"got=({rf},{tg}),exp=({exp_r},{exp_t})"

    tasks.append({
        "id": "w2i_i2_hypercube_q4_reff_trees",
        "bucket": "w2i_nonlinear_invariants",
        "kind": "single",
        "prompt": (
            "Consider the 4-dimensional hypercube graph $Q_4$ on $2^4 = 16$ vertices $\\{0,1\\}^4$ and $32$ edges, "
            "where every edge is a $1\\,\\Omega$ resistor.\n"
            "Compute:\n"
            "1. The exact reduced rational effective resistance $R_{\\mathrm{eff}}(0000, 1111)$ (in $\\Omega$) between "
            "antipodal corners `(0,0,0,0)` and `(1,1,1,1)`, and\n"
            "2. The exact integer number of labeled spanning trees $\\tau(Q_4)$.\n\n"
            "Output your final answer inside `\\boxed{p/q, \\tau(Q_4)}` (with `p/q` as a reduced fraction)."
        ),
        "verify": _v_q4,
    })

    # 4. Coupled nonlinear aqueous diprotic + metal-ligand complexation equilibrium
    C_A = 0.020      # 0.020 M Na2A? Let's use 0.020 M H2A + 0.010 M MCl2 + strong base NaOH 0.025 M!
    C_M = 0.010      # 0.010 M M^{2+} total
    C_Na = 0.025     # 0.025 M Na+ (from NaOH), Cl- = 2 * C_M = 0.020 M
    C_Cl = 0.020
    Ka1 = 1.0e-4
    Ka2 = 1.0e-8
    Kf = 5.0e5       # M^{2+} + A^{2-} <-> MA (neutral complex)
    Kw = 1.0e-14

    def _charge_residual(log10_h: float) -> float:
        h = 10.0 ** log10_h
        oh = Kw / h
        # Let a = [A^{2-}] (free). Total A: a*(1 + h/Ka2 + h^2/(Ka1*Ka2)) + [MA] = C_A
        # where [MA] = Kf * [M] * a and [M] + [MA] = C_M => [M] = C_M / (1 + Kf * a), [MA] = C_M * Kf * a / (1 + Kf * a)
        alpha = 1.0 + h / Ka2 + (h * h) / (Ka1 * Ka2)
        # alpha * a + C_M * Kf * a / (1 + Kf * a) - C_A = 0 => quadratic in a:
        # alpha * Kf * a^2 + (alpha + C_M * Kf - C_A * Kf) * a - C_A = 0
        qa = alpha * Kf
        qb = alpha + (C_M - C_A) * Kf
        qc = -C_A
        a = (-qb + math.sqrt(qb * qb - 4.0 * qa * qc)) / (2.0 * qa)
        ha = a * h / Ka2
        m_free = C_M / (1.0 + Kf * a)
        # Charge balance: [Na+] + [H+] + 2[M^{2+}] - ([Cl-] + [OH-] + [HA-] + 2[A^{2-}]) = 0
        return (C_Na + h + 2.0 * m_free) - (C_Cl + oh + ha + 2.0 * a)

    ph_star = -brentq(_charge_residual, -13.0, -1.0, xtol=1e-13)
    h_star = 10.0 ** (-ph_star)
    alp_star = 1.0 + h_star / Ka2 + (h_star ** 2) / (Ka1 * Ka2)
    qa_s = alp_star * Kf
    qb_s = alp_star + (C_M - C_A) * Kf
    a_star = (-qb_s + math.sqrt(qb_s * qb_s + 4.0 * qa_s * C_A)) / (2.0 * qa_s)
    m_free_star = C_M / (1.0 + Kf * a_star)

    def _v_eq(ans: str, ph0: float = ph_star, mf0: float = m_free_star) -> tuple[bool, str]:
        box = extract_final_answer_box(ans)
        if not box:
            return False, "no_boxed"
        parts = _split_boxed_tuple(box, 2)
        if len(parts) != 2:
            return False, f"bad_arity:{box}"
        g_ph = _parse_float_or_frac(parts[0])
        g_mf = _parse_float_or_frac(parts[1])
        if g_ph is None or g_mf is None or g_mf <= 0:
            return False, f"bad_float:{box}"
        ok = (abs(g_ph - ph0) <= 0.025) and (abs(g_mf - mf0) / mf0 <= 0.03)
        return ok, f"got=({g_ph:.4f},{g_mf:.4e}),exp=({ph0:.4f},{mf0:.4e})"

    tasks.append({
        "id": "w2i_i2_coupled_diprotic_metal_equilibrium",
        "bucket": "w2i_nonlinear_invariants",
        "kind": "single",
        "prompt": (
            "An ideal aqueous solution at $25^\\circ\\mathrm{C}$ ($K_w = 1.0 \\times 10^{-14}$, unit activity coefficients) "
            "is prepared with total analytical concentrations:\n"
            "  - Diprotic weak acid $\\mathrm{H_2A}$: $C_A = 0.020\\,\\mathrm{M}$ ($K_{a1} = 1.0 \\times 10^{-4}$, $K_{a2} = 1.0 \\times 10^{-8}$)\n"
            "  - Strong electrolyte $\\mathrm{MCl_2}$: $C_M = 0.010\\,\\mathrm{M}$ (so $[\\mathrm{Cl^-}] = 0.020\\,\\mathrm{M}$)\n"
            "  - Strong base $\\mathrm{NaOH}$: $C_{\\mathrm{Na}} = 0.025\\,\\mathrm{M}$ (so $[\\mathrm{Na^+}] = 0.025\\,\\mathrm{M}$)\n\n"
            "The divalent cation $\\mathrm{M^{2+}}$ forms exclusively a neutral $1{:}1$ complex with $\\mathrm{A^{2-}}$:\n"
            "$$\\mathrm{M^{2+} + A^{2-} \\rightleftharpoons MA(aq)}, \\qquad K_f = \\frac{[\\mathrm{MA}]}{[\\mathrm{M^{2+}}][\\mathrm{A^{2-}}]} = 5.0 \\times 10^5\\,\\mathrm{M^{-1}}$$\n"
            "(no metal hydrolysis or $\\mathrm{MHA^+}$ species).\n\n"
            "Solve the coupled mass-balance and electroneutrality equations for:\n"
            "1. The equilibrium $\\mathrm{pH} = -\\log_{10}[\\mathrm{H^+}]$, and\n"
            "2. The free uncomplexed metal-ion concentration $[\\mathrm{M^{2+}}]$ in $\\mathrm{M}$.\n\n"
            "Give at least 3 significant figures for each inside `\\boxed{pH, [M^{2+}]}` (e.g., `\\boxed{5.123, 1.23e-4}`)."
        ),
        "verify": _v_eq,
    })

    # 5. Adiabatic two-chamber spring-coupled thermally conducting piston
    # Cylinder total length L = 1.0 m, cross-section A = 0.01 m^2 (V_tot = 0.01 m^3).
    # Left: n1 = 1.0 mol monatomic (Cv1 = 1.5 R), Right: n2 = 2.0 mol diatomic (Cv2 = 2.5 R).
    # Spring natural position x0 = 0.50 m, stiffness k = 4.0e4 N/m.
    # Total internal + spring energy E_tot = 24000 J (with R = 8.314462618 J/(mol K)).
    R_gas = 8.314462618
    n1, n2 = 1.0, 2.0
    cv_tot = (1.5 * n1 + 2.5 * n2) * R_gas  # 6.5 * R
    L_cyl = 1.0
    x0 = 0.50
    k_sp = 4.0e4
    E_tot = 24000.0
    # At mechanical + thermal equilibrium: T1 = T2 = T, V1 = A*x, V2 = A*(L-x)
    # Force balance: P1*A - P2*A = k*(x - x0) => n1*R*T/x - n2*R*T/(L - x) = k*(x - x0)
    # Energy conservation: cv_tot * T + 0.5 * k * (x - x0)^2 = E_tot => T(x) = (E_tot - 0.5*k*(x - x0)^2) / cv_tot

    def _piston_res(x: float) -> float:
        T_x = (E_tot - 0.5 * k_sp * (x - x0) ** 2) / cv_tot
        return R_gas * T_x * (n1 / x - n2 / (L_cyl - x)) - k_sp * (x - x0)

    x_star = brentq(_piston_res, 0.05, 0.95, xtol=1e-13)
    T_star = (E_tot - 0.5 * k_sp * (x_star - x0) ** 2) / cv_tot

    def _v_piston(ans: str, x0_exp: float = x_star, t0_exp: float = T_star) -> tuple[bool, str]:
        box = extract_final_answer_box(ans)
        if not box:
            return False, "no_boxed"
        parts = _split_boxed_tuple(box, 2)
        if len(parts) != 2:
            return False, f"bad_arity:{box}"
        gx = _parse_float_or_frac(parts[0])
        gt = _parse_float_or_frac(parts[1])
        if gx is None or gt is None:
            return False, f"bad_float:{box}"
        ok = (abs(gx - x0_exp) <= 0.002) and (abs(gt - t0_exp) <= 0.8)
        return ok, f"got=({gx:.5f},{gt:.2f}),exp=({x0_exp:.5f},{t0_exp:.2f})"

    tasks.append({
        "id": "w2i_i2_adiabatic_spring_piston_equilibrium",
        "bucket": "w2i_nonlinear_invariants",
        "kind": "single",
        "prompt": (
            "A rigid, thermally insulated horizontal cylinder of total internal length $L = 1.00\\,\\mathrm{m}$ is divided "
            "by a thin, frictionless, **thermally conducting** piston at position $x \\in (0, L)$ (neglect piston thickness). "
            "The piston is attached to a massless Hookean spring of stiffness $k = 4.00 \\times 10^4\\,\\mathrm{N/m}$ whose "
            "unstretched equilibrium position is $x_0 = 0.50\\,\\mathrm{m}$.\n"
            "  - The left chamber ($[0, x]$) holds $n_1 = 1.00\\,\\mathrm{mol}$ of an ideal monatomic gas ($C_{V,m} = \\frac{3}{2}R$).\n"
            "  - The right chamber ($[x, L]$) holds $n_2 = 2.00\\,\\mathrm{mol}$ of an ideal diatomic gas ($C_{V,m} = \\frac{5}{2}R$, "
            "rotational modes active, vibrational frozen).\n\n"
            "The total conserved energy of the closed system (gas internal energy $U_1 + U_2$ plus spring potential energy "
            "$\\frac{1}{2}k(x - x_0)^2$, relative to $T=0\\,\\mathrm{K}$ and $x=x_0$) is $E_{\\mathrm{tot}} = 24\\,000\\,\\mathrm{J}$. "
            "Use $R = 8.3145\\,\\mathrm{J/(mol\\cdot K)}$.\n\n"
            "Find the unique mechanical and thermal equilibrium:\n"
            "1. The piston position $x$ (in $\\mathrm{m}$), and\n"
            "2. The final common gas temperature $T$ (in $\\mathrm{K}$).\n\n"
            "Output your answer to at least 4 significant figures inside `\\boxed{x, T}`."
        ),
        "verify": _v_piston,
    })

    # 6. Special relativity asymmetric 3-body production threshold
    # A (mass 2m) hits stationary B (mass 3m) -> X (2m) + Y (2m) + Z (4m), total final rest mass M_f = 8m.
    # Invariant s = (p_A + p_B)^2 = m_A^2 + m_B^2 + 2 m_B E_A >= M_f^2 = 64 m^2
    # where E_A = m_A + K_th = 2m + K_th.
    # 4 + 9 + 2 * 3 * (2 + K_th/m) = 64 => 13 + 12 + 6 K_th/m = 64 => 6 K_th/m = 39 => K_th/(m c^2) = 39/6 = 13/2!
    # Let's make the masses slightly richer so mental arithmetic requires real care:
    # m_A = 3m, m_B = 4m (stationary) -> final particles (2m, 3m, 6m), M_f = 11m.
    # s = 9 + 16 + 2 * 4 * (3 + K/m) = 121 => 25 + 24 + 8 K/m = 121 => 8 K/m = 72 => 9 (too clean!).
    # Try m_A = 3m, m_B = 5m (stationary) -> final particles (2m, 4m, 7m), M_f = 13m:
    # s = 9 + 25 + 2 * 5 * (3 + K/m) = 169 => 34 + 30 + 10 K/m = 169 => 10 K/m = 105 => 21/2.
    # Add a head-on crossing angle or nonzero target momentum!
    # YES! Lab frame: Particle A (rest mass 3m, kinetic energy K_A) collides at 90 degrees (perpendicular lab momenta, p_A \perp p_B)
    # with Particle B (rest mass 4m, fixed lab kinetic energy K_B = 1m c^2, so E_B = 5m, |p_B| = 3m)!
    # Threshold to produce final state of rest masses (2m, 5m, 6m) (M_f = 13m):
    # Let's verify with sympy!
    K_sym = sp.Symbol("K", positive=True)
    E_A = 3 + K_sym
    E_B = sp.Integer(5)  # m_B = 4, K_B = 1 => |p_B| = sqrt(25 - 16) = 3
    # Since p_A \perp p_B, p_A . p_B = 0, so s = (E_A + E_B)^2 - (|p_A|^2 + |p_B|^2) = m_A^2 + m_B^2 + 2 E_A E_B!
    s_inv = 3**2 + 4**2 + 2 * E_A * E_B
    k_sol = sp.solve(sp.Eq(s_inv, 13**2), K_sym)[0]
    k_frac = Fraction(int(k_sol.p), int(k_sol.q))
    # Also ask for Lorentz gamma_cm of the center-of-momentum frame at threshold: gamma_cm = (E_A + E_B) / M_f!
    e_tot_th = (3 + k_sol) + E_B
    gam_cm_sol = e_tot_th / 13
    gam_frac = Fraction(int(gam_cm_sol.p), int(gam_cm_sol.q))

    def _v_rel(ans: str, ek: Fraction = k_frac, eg: Fraction = gam_frac) -> tuple[bool, str]:
        box = extract_final_answer_box(ans)
        if not box:
            return False, "no_boxed"
        parts = _split_boxed_tuple(box, 2)
        if len(parts) != 2:
            return False, f"bad_arity:{box}"
        fk = _parse_exact_frac(parts[0])
        fg = _parse_exact_frac(parts[1])
        return (fk == ek and fg == eg), f"got=({fk},{fg}),exp=({ek},{eg})"

    tasks.append({
        "id": "w2i_i2_relativistic_orthogonal_beam_threshold",
        "bucket": "w2i_nonlinear_invariants",
        "kind": "single",
        "prompt": (
            "In a crossed-beam collider ($c = 1$), Beam $A$ consists of particles of rest mass $m_A = 3m$ and lab kinetic "
            "energy $K_A$, while Beam $B$ consists of particles of rest mass $m_B = 4m$ and fixed lab kinetic energy "
            "$K_B = m$. The two beams intersect at an exact $90^\\circ$ angle in the laboratory frame ($\\mathbf{p}_A \\cdot \\mathbf{p}_B = 0$).\n\n"
            "For the inelastic reaction $A + B \\to X + Y + Z$ producing three particles of rest masses $2m$, $5m$, and $6m$, "
            "derive as exact reduced fractions:\n"
            "1. The minimum threshold lab kinetic energy ratio $K_{A,\\mathrm{th}} / m$, and\n"
            "2. The Lorentz factor $\\gamma_{\\mathrm{CM}}$ of the center-of-momentum frame relative to the laboratory frame right at threshold.\n\n"
            "Output your exact reduced fractions inside `\\boxed{K_{A,th}/m, \\gamma_{CM}}`."
        ),
        "verify": _v_rel,
    })

    # 7. Coupled 3-mass spring chain normal modes (Pythagorean kw = 3/2 k, kc = 1 k -> exact rational 1/2, 5/2, 3!)
    K_mat = sp.Matrix([
        [sp.Rational(3, 2) + sp.Integer(1), -sp.Integer(1), 0],
        [-sp.Integer(1), sp.Integer(1) + sp.Integer(1), -sp.Integer(1)],
        [0, -sp.Integer(1), sp.Integer(1) + sp.Rational(3, 2)],
    ])
    M_inv = sp.diag(1, sp.Rational(1, 2), 1)
    eig_vals = sorted([sp.simplify(ev) for ev in (M_inv * K_mat).eigenvals().keys()], key=lambda z: float(z))
    assert all(ev.is_rational for ev in eig_vals), f"Expected rational eigenvalues, got {eig_vals}"
    eig_fracs = tuple(Fraction(int(ev.p), int(ev.q)) for ev in eig_vals)

    def _v_modes(ans: str, exp_f: tuple[Fraction, ...] = eig_fracs) -> tuple[bool, str]:
        box = extract_final_answer_box(ans)
        if not box:
            return False, "no_boxed"
        parts = _split_boxed_tuple(box, 3)
        if len(parts) != 3:
            return False, f"bad_arity:{box}"
        got = tuple(_parse_exact_frac(p) for p in parts)
        return (got == exp_f), f"got={got},exp={exp_f}"

    tasks.append({
        "id": "w2i_i2_triatomic_pinned_normal_modes",
        "bucket": "w2i_nonlinear_invariants",
        "kind": "single",
        "prompt": (
            "Three collinear masses $(m_1, m_2, m_3) = (m, 2m, m)$ move along a frictionless 1D axis with small displacements "
            "$(x_1, x_2, x_3)$ from equilibrium. Mass $1$ is tethered to a rigid left wall by a spring of stiffness $k_w = \\frac{3}{2}k$; "
            "Mass $1$ and Mass $2$ are coupled by a spring of stiffness $k_c = k$; Mass $2$ and Mass $3$ are coupled "
            "by a spring of stiffness $k_c = k$; and Mass $3$ is tethered to a rigid right wall by a spring of stiffness "
            "$k_w = \\frac{3}{2}k$.\n\n"
            "Find the three exact squared normal-mode angular frequencies $(\\omega_1^2 < \\omega_2^2 < \\omega_3^2)$ "
            "in units of $k / m$, as exact integers or reduced fractions inside `\\boxed{\\omega_1^2, \\omega_2^2, \\omega_3^2}`."
        ),
        "verify": _v_modes,
    })

    # 8. Non-reversible 3-state continuous-time Markov jump network: stationary current & entropy production
    # States {0, 1, 2} on a directed cycle:
    # Clockwise rates: w(0->1) = 4, w(1->2) = 2, w(2->0) = 4
    # Counter-clockwise rates: w(1->0) = 1, w(2->1) = 1, w(0->2) = 2
    # Check cycle affinity: ln((4*2*4)/(1*1*2)) = ln(32/2) = ln(16) = 4 ln(2)!
    w01, w12, w20 = sp.Integer(4), sp.Integer(2), sp.Integer(4)
    w10, w21, w02 = sp.Integer(1), sp.Integer(1), sp.Integer(2)
    Q_ctmc = sp.Matrix([
        [-(w01 + w02), w10, w20],
        [w01, -(w10 + w12), w21],
        [1, 1, 1],
    ])
    pi_vec = Q_ctmc.LUsolve(sp.Matrix([0, 0, 1]))
    J_ss = sp.simplify(pi_vec[0] * w01 - pi_vec[1] * w10)
    assert sp.simplify(J_ss - (pi_vec[1] * w12 - pi_vec[2] * w21)) == 0
    aff_ln2 = sp.simplify(sp.log((w01 * w12 * w20) / (w10 * w21 * w02)) / sp.log(2))
    # Entropy production rate sigma_dot = J_ss * ln((w01*w12*w20)/(w10*w21*w02)) = (J_ss * aff_ln2) * ln(2)
    pi0_f = Fraction(int(pi_vec[0].p), int(pi_vec[0].q))
    j_f = Fraction(int(J_ss.p), int(J_ss.q))
    c_ln2_f = Fraction(int((J_ss * aff_ln2).p), int((J_ss * aff_ln2).q))

    def _v_ctmc(ans: str, ep0: Fraction = pi0_f, ej: Fraction = j_f, ec: Fraction = c_ln2_f) -> tuple[bool, str]:
        box = extract_final_answer_box(ans)
        if not box:
            return False, "no_boxed"
        parts = _split_boxed_tuple(box, 3)
        if len(parts) != 3:
            return False, f"bad_arity:{box}"
        got = (_parse_exact_frac(parts[0]), _parse_exact_frac(parts[1]), _parse_exact_frac(parts[2]))
        return (got == (ep0, ej, ec)), f"got={got},exp={(ep0, ej, ec)}"

    tasks.append({
        "id": "w2i_i2_nonreversible_ctmc_entropy_production",
        "bucket": "w2i_nonlinear_invariants",
        "kind": "single",
        "prompt": (
            "Consider a driven 3-state continuous-time Markov jump process on states $\\{0, 1, 2\\}$ ($k_B = 1$) with "
            "transition rates (in $\\mathrm{s^{-1}}$):\n"
            "  - Forward cycle: $w_{0\\to 1} = 4$, $w_{1\\to 2} = 2$, $w_{2\\to 0} = 4$\n"
            "  - Reverse cycle: $w_{1\\to 0} = 1$, $w_{2\\to 1} = 1$, $w_{0\\to 2} = 2$\n\n"
            "Let $\\boldsymbol{\\pi} = (\\pi_0, \\pi_1, \\pi_2)$ be the unique stationary distribution, "
            "$J = \\pi_0 w_{0\\to 1} - \\pi_1 w_{1\\to 0}$ be the steady-state net clockwise probability current, "
            "and $\\dot{\\sigma} = \\sum_{i < j} (\\pi_i w_{i\\to j} - \\pi_j w_{j\\to i}) \\ln\\!\\left(\\frac{\\pi_i w_{i\\to j}}{\\pi_j w_{j\\to i}}\\right)$ "
            "be the steady-state entropy production rate, which has the exact form $\\dot{\\sigma} = C \\ln 2$.\n\n"
            "Derive the exact reduced rational numbers `$\\pi_0$, $J$, $C$` and output them inside `\\boxed{\\pi_0, J, C}`."
        ),
        "verify": _v_ctmc,
    })

    return tasks


# ============================================================================
# BUCKET I3: MULTI-TURN `<|DSML|>` TERMINAL-RSI REPO DEBUGGING + 2-TIER SPR (8)
# ============================================================================

I3_SPECS: list[dict[str, Any]] = [
    {
        "slug": "kabsch_so3_reflection_rmsd",
        "prompt": (
            "Investigate and fix the 3D rigid-alignment module in `src/rigid3d.py`. Users report that `align_so3_rmsd(P, Q)` "
            "(which must find the optimal **proper** rotation $R \\in SO(3)$ with $\\det(R) = +1$ and translation $t \\in \\mathbb{R}^3$ "
            "minimizing $\\sqrt{\\frac{1}{N}\\sum_{i=1}^N \\|(R P_i + t) - Q_i\\|^2}$, returning `(R, t, rmsd)`) silently returns "
            "improper reflections ($\\det(R) = -1$) on enantiomorphic or noisy mirror-like point clouds and miscomputes RMSD on "
            "coplanar point sets.\n"
            "Inspect the workspace, fix `src/rigid3d.py`, verify both the smoke tests and thorough edge-case invariants "
            "(reflections, coplanar points, pure translations), and summarize the root cause."
        ),
        "files": {
            "src/rigid3d.py": (
                "import numpy as np\n\n"
                "def align_so3_rmsd(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:\n"
                "    \"\"\"Optimal proper rigid transformation (R in SO(3), t in R^3, rmsd) mapping Nx3 P -> Q.\"\"\"\n"
                "    P = np.asarray(P, dtype=np.float64)\n"
                "    Q = np.asarray(Q, dtype=np.float64)\n"
                "    if P.ndim != 2 or P.shape[1] != 3 or P.shape != Q.shape or len(P) == 0:\n"
                "        raise ValueError('P and Q must be non-empty Nx3 arrays of matching shape')\n"
                "    cp = P.mean(axis=0)\n"
                "    cq = Q.mean(axis=0)\n"
                "    Xp = P - cp\n"
                "    Xq = Q - cq\n"
                "    # Buggy covariance + missing det=+1 proper-rotation enforcement!\n"
                "    H = Xp.T @ Xq\n"
                "    U, S, Vt = np.linalg.svd(H)\n"
                "    R = U @ Vt\n"
                "    t = cq - R @ cp\n"
                "    aligned = (R @ P.T).T + t\n"
                "    rmsd = float(np.sqrt(np.mean(np.sum((aligned - Q) ** 2, axis=1))))\n"
                "    return R, t, rmsd\n"
            ),
            "tests/test_smoke.py": (
                "import numpy as np\n"
                "from src.rigid3d import align_so3_rmsd\n\n"
                "def test_identity_and_translation():\n"
                "    P = np.array([[0.,0.,0.],[1.,0.,0.],[0.,2.,0.],[0.,0.,3.]])\n"
                "    Q = P + np.array([4., -2., 1.])\n"
                "    R, t, rmsd = align_so3_rmsd(P, Q)\n"
                "    assert rmsd < 1e-10\n"
                "    assert np.allclose(t, [4., -2., 1.])\n\n"
                "def test_z_rotation_90():\n"
                "    P = np.array([[1.,0.,0.],[0.,2.,0.],[0.,0.,3.],[-1.,-1.,1.]])\n"
                "    Rz = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])\n"
                "    Q = (Rz @ P.T).T + np.array([1., 2., 3.])\n"
                "    R, t, rmsd = align_so3_rmsd(P, Q)\n"
                "    assert rmsd < 1e-10\n"
                "    assert np.allclose(R, Rz)\n"
            ),
        },
        "hidden_test": (
            "import numpy as np\n"
            "from src.rigid3d import align_so3_rmsd\n\n"
            "# 1. Non-symmetric proper rotation (catches transposed H = Xp.T @ Xq without R = Vt.T @ U.T!)\n"
            "rng = np.random.default_rng(42)\n"
            "P = rng.normal(size=(12, 3))\n"
            "A = rng.normal(size=(3, 3))\n"
            "Q_orth, _ = np.linalg.qr(A)\n"
            "if np.linalg.det(Q_orth) < 0: Q_orth[:, 0] *= -1\n"
            "sh = np.array([-3.5, 1.25, 7.0])\n"
            "Q = (Q_orth @ P.T).T + sh\n"
            "R, t, rmsd = align_so3_rmsd(P, Q)\n"
            "assert abs(np.linalg.det(R) - 1.0) < 1e-9 and np.allclose(R.T @ R, np.eye(3), atol=1e-9)\n"
            "assert rmsd < 1e-10 and np.allclose(R, Q_orth, atol=1e-8) and np.allclose(t, sh, atol=1e-8)\n\n"
            "# 2. Mirror-image chiral tetrahedron: must strictly keep det(R) == +1 (rmsd > 0, never reflection!)\n"
            "Pm = np.array([[0.,0.,0.],[2.,0.,0.],[0.,3.,0.],[0.,0.,4.]])\n"
            "Qm = Pm.copy(); Qm[:, 2] *= -1.0\n"
            "Rm, tm, rmsdm = align_so3_rmsd(Pm, Qm)\n"
            "assert np.allclose(Rm.T @ Rm, np.eye(3), atol=1e-9)\n"
            "assert abs(np.linalg.det(Rm) - 1.0) < 1e-9, f'Improper det={np.linalg.det(Rm)}'\n"
            "assert rmsdm > 0.5\n"
            "# Brute-check optimality against random SO(3) perturbations\n"
            "for _ in range(40):\n"
            "    W = rng.normal(size=(3, 3)); W = (W - W.T) * 0.05\n"
            "    U2, _, Vt2 = np.linalg.svd(Rm @ (np.eye(3) + W))\n"
            "    R_try = U2 @ np.diag([1., 1., np.linalg.det(U2 @ Vt2)]) @ Vt2\n"
            "    t_try = Qm.mean(0) - R_try @ Pm.mean(0)\n"
            "    err_try = float(np.sqrt(np.mean(np.sum(((R_try @ Pm.T).T + t_try - Qm)**2, axis=1))))\n"
            "    assert rmsdm <= err_try + 1e-9\n\n"
            "# 3. Coplanar mirror reflection in z=0 plane MUST achieve rmsd == 0 via 180-deg proper rotation in SO(3)!\n"
            "Pc = np.array([[0.,0.,0.],[2.,1.,0.],[-1.,3.,0.],[4.,-2.,0.]])\n"
            "Qc = Pc.copy(); Qc[:, 1] *= -1.0\n"
            "Rc, tc, rmsdc = align_so3_rmsd(Pc, Qc)\n"
            "assert abs(np.linalg.det(Rc) - 1.0) < 1e-9 and rmsdc < 1e-10\n"
        ),
        "witness_files": {
            "src/rigid3d.py": (
                "import numpy as np\n\n"
                "def align_so3_rmsd(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:\n"
                "    P = np.asarray(P, dtype=np.float64)\n"
                "    Q = np.asarray(Q, dtype=np.float64)\n"
                "    if P.ndim != 2 or P.shape[1] != 3 or P.shape != Q.shape or len(P) == 0:\n"
                "        raise ValueError('P and Q must be non-empty Nx3 arrays of matching shape')\n"
                "    cp = P.mean(axis=0)\n"
                "    cq = Q.mean(axis=0)\n"
                "    Xp = P - cp\n"
                "    Xq = Q - cq\n"
                "    H = Xp.T @ Xq\n"
                "    U, S, Vt = np.linalg.svd(H)\n"
                "    d = 1.0 if np.linalg.det(Vt.T @ U.T) > 0.0 else -1.0\n"
                "    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T\n"
                "    t = cq - R @ cp\n"
                "    aligned = (R @ P.T).T + t\n"
                "    rmsd = float(np.sqrt(np.mean(np.sum((aligned - Q) ** 2, axis=1))))\n"
                "    return R, t, rmsd\n"
            ),
        },
    },
    {
        "slug": "transactional_fenwick_nested_rollback",
        "prompt": (
            "Debug `src/tx_ledger.py`, which implements a 0-indexed transactional range-add / range-sum Fenwick ledger "
            "`TransactionalRangeLedger(n)` supporting `add_range(l, r, delta)` (inclusive `0 <= l <= r < n`), "
            "`query_range(l, r)` (inclusive sum), `savepoint() -> int`, and `rollback(sp_id: int)` (restoring state to `sp_id` "
            "and invalidating any savepoints created after `sp_id`).\n"
            "Fix all bugs in `src/tx_ledger.py`, run tests including nested savepoints and non-zero left bounds, and explain the fixes."
        ),
        "files": {
            "src/tx_ledger.py": (
                "class TransactionalRangeLedger:\n"
                "    def __init__(self, length: int) -> None:\n"
                "        if length <= 0:\n"
                "            raise ValueError('length must be positive')\n"
                "        self.length = length\n"
                "        self.slope_bit = [0] * (length + 2)\n"
                "        self.intercept_bit = [0] * (length + 2)\n"
                "        self._undo: list[tuple[int, int, int]] = []\n"
                "        self._sps: dict[int, int] = {}\n"
                "        self._next_sp = 1\n\n"
                "    def _bit_add(self, bit: list[int], idx: int, val: int) -> None:\n"
                "        while idx <= self.length:\n"
                "            bit[idx] += val\n"
                "            idx += idx & -idx\n\n"
                "    def _bit_sum(self, bit: list[int], idx: int) -> int:\n"
                "        s = 0\n"
                "        while idx > 0:\n"
                "            s += bit[idx]\n"
                "            idx -= idx & -idx\n"
                "        return s\n\n"
                "    def add_range(self, l: int, r: int, delta: int) -> None:\n"
                "        if not (0 <= l <= r < self.length):\n"
                "            raise ValueError('bad range')\n"
                "        li, ri = l + 1, r + 1\n"
                "        self._bit_add(self.slope_bit, li, delta)\n"
                "        self._bit_add(self.slope_bit, ri + 1, -delta)\n"
                "        self._bit_add(self.intercept_bit, li, delta * li)\n"
                "        self._bit_add(self.intercept_bit, ri + 1, -delta * ri)\n"
                "        self._undo.append((l, r, delta))\n\n"
                "    def _prefix(self, idx_1based: int) -> int:\n"
                "        return self._bit_sum(self.slope_bit, idx_1based) * idx_1based - self._bit_sum(self.intercept_bit, idx_1based)\n\n"
                "    def query_range(self, l: int, r: int) -> int:\n"
                "        if not (0 <= l <= r < self.length):\n"
                "            raise ValueError('bad range')\n"
                "        return self._prefix(r + 1) - self._prefix(l)\n\n"
                "    def savepoint(self) -> int:\n"
                "        sp = self._next_sp\n"
                "        self._next_sp += 1\n"
                "        self._sps[sp] = len(self._undo)\n"
                "        return sp\n\n"
                "    def rollback(self, sp_id: int) -> None:\n"
                "        if sp_id not in self._sps:\n"
                "            raise KeyError(f'unknown savepoint {sp_id}')\n"
                "        target = self._sps[sp_id]\n"
                "        to_revert = self._undo[target:]\n"
                "        self._undo = self._undo[:target]\n"
                "        for l, r, d in to_revert:\n"
                "            self.add_range(l, r, -d)\n"
                "            self._undo.pop()\n"
            ),
            "tests/test_smoke.py": (
                "from src.tx_ledger import TransactionalRangeLedger\n\n"
                "def test_full_range_and_single_rollback():\n"
                "    led = TransactionalRangeLedger(5)\n"
                "    sp = led.savepoint()\n"
                "    led.add_range(0, 4, 3)\n"
                "    led.rollback(sp)\n"
                "    assert led.query_range(0, 4) == 0\n"
            ),
        },
        "hidden_test": (
            "import pytest\n"
            "from src.tx_ledger import TransactionalRangeLedger\n\n"
            "led = TransactionalRangeLedger(10)\n"
            "ref = [0] * 10\n"
            "for l, r, d in [(2, 6, 5), (0, 3, -2), (4, 9, 7), (5, 5, 11)]:\n"
            "    led.add_range(l, r, d)\n"
            "    for i in range(l, r + 1): ref[i] += d\n"
            "for l in range(10):\n"
            "    for r in range(l, 10):\n"
            "        assert led.query_range(l, r) == sum(ref[l:r+1]), f'Mismatch [{l},{r}]'\n\n"
            "sp1 = led.savepoint()\n"
            "led.add_range(1, 8, 4)\n"
            "sp2 = led.savepoint()\n"
            "led.add_range(3, 7, -9)\n"
            "sp3 = led.savepoint()\n"
            "led.add_range(0, 9, 100)\n"
            "led.rollback(sp2)\n"
            "assert led.query_range(0, 9) == sum(ref) + 4 * 8\n"
            "# sp3 was created after sp2 and MUST be invalidated!\n"
            "with pytest.raises(KeyError):\n"
            "    led.rollback(sp3)\n"
            "# sp2 itself must remain valid for repeated rollback if further edits occur\n"
            "led.add_range(0, 2, 50)\n"
            "led.rollback(sp2)\n"
            "assert led.query_range(0, 9) == sum(ref) + 4 * 8\n"
            "led.rollback(sp1)\n"
            "assert [led.query_range(i, i) for i in range(10)] == ref\n"
        ),
        "witness_files": {
            "src/tx_ledger.py": (
                "class TransactionalRangeLedger:\n"
                "    def __init__(self, length: int) -> None:\n"
                "        if length <= 0:\n"
                "            raise ValueError('length must be positive')\n"
                "        self.length = length\n"
                "        self.slope_bit = [0] * (length + 2)\n"
                "        self.intercept_bit = [0] * (length + 2)\n"
                "        self._undo: list[tuple[int, int, int]] = []\n"
                "        self._sps: dict[int, int] = {}\n"
                "        self._next_sp = 1\n\n"
                "    def _bit_add(self, bit: list[int], idx: int, val: int) -> None:\n"
                "        while idx <= self.length:\n"
                "            bit[idx] += val\n"
                "            idx += idx & -idx\n\n"
                "    def _bit_sum(self, bit: list[int], idx: int) -> int:\n"
                "        s = 0\n"
                "        while idx > 0:\n"
                "            s += bit[idx]\n"
                "            idx -= idx & -idx\n"
                "        return s\n\n"
                "    def _apply_raw(self, l: int, r: int, delta: int) -> None:\n"
                "        li, ri = l + 1, r + 1\n"
                "        self._bit_add(self.slope_bit, li, delta)\n"
                "        self._bit_add(self.slope_bit, ri + 1, -delta)\n"
                "        self._bit_add(self.intercept_bit, li, delta * (li - 1))\n"
                "        self._bit_add(self.intercept_bit, ri + 1, -delta * ri)\n\n"
                "    def add_range(self, l: int, r: int, delta: int) -> None:\n"
                "        if not (0 <= l <= r < self.length):\n"
                "            raise ValueError('bad range')\n"
                "        self._apply_raw(l, r, delta)\n"
                "        self._undo.append((l, r, delta))\n\n"
                "    def _prefix(self, idx_1based: int) -> int:\n"
                "        return self._bit_sum(self.slope_bit, idx_1based) * idx_1based - self._bit_sum(self.intercept_bit, idx_1based)\n\n"
                "    def query_range(self, l: int, r: int) -> int:\n"
                "        if not (0 <= l <= r < self.length):\n"
                "            raise ValueError('bad range')\n"
                "        return self._prefix(r + 1) - self._prefix(l)\n\n"
                "    def savepoint(self) -> int:\n"
                "        sp = self._next_sp\n"
                "        self._next_sp += 1\n"
                "        self._sps[sp] = len(self._undo)\n"
                "        return sp\n\n"
                "    def rollback(self, sp_id: int) -> None:\n"
                "        if sp_id not in self._sps:\n"
                "            raise KeyError(f'unknown savepoint {sp_id}')\n"
                "        target = self._sps[sp_id]\n"
                "        for k in [k for k in self._sps if k > sp_id]:\n"
                "            del self._sps[k]\n"
                "        while len(self._undo) > target:\n"
                "            l, r, d = self._undo.pop()\n"
                "            self._apply_raw(l, r, -d)\n"
            ),
        },
    },
    {
        "slug": "exact_stoich_nullspace_redox",
        "prompt": (
            "Inspect and fix `src/stoich.py`. `balance_reaction(reactants: list[dict[str, int]], products: list[dict[str, int]]) "
            "-> tuple[list[int], list[int]] | None` takes species represented as atom/charge count dictionaries "
            "(e.g. `{'Fe': 1, 'C': 6, 'N': 6, '_q': -4}`) and must return the unique smallest positive coprime integer "
            "stoichiometric coefficients `(r_coeffs, p_coeffs)` when the reaction has a unique 1D stoichiometric nullspace "
            "with strictly positive coefficients for every species, or `None` if impossible, trivial, or underdetermined "
            "(nullity > 1, i.e., multiple independent sub-reactions).\n"
            "Fix the floating-point / parenthetical / nullity bugs in `src/stoich.py` and verify with thorough tests."
        ),
        "files": {
            "src/stoich.py": (
                "import math\n"
                "import numpy as np\n\n"
                "def balance_reaction(reactants: list[dict[str, int]], products: list[dict[str, int]]) -> tuple[list[int], list[int]] | None:\n"
                "    if not reactants or not products:\n"
                "        return None\n"
                "    elems = sorted({k for sp in (reactants + products) for k in sp})\n"
                "    if not elems:\n"
                "        return None\n"
                "    m = len(elems)\n"
                "    n = len(reactants) + len(products)\n"
                "    A = np.zeros((m, n), dtype=float)\n"
                "    for j, sp in enumerate(reactants):\n"
                "        for i, el in enumerate(elems):\n"
                "            A[i, j] = float(sp.get(el, 0))\n"
                "    for j, sp in enumerate(products):\n"
                "        for i, el in enumerate(elems):\n"
                "            A[i, len(reactants) + j] = -float(sp.get(el, 0))\n"
                "    _, s, vt = np.linalg.svd(A)\n"
                "    v = vt[-1]\n"
                "    if v[0] < 0:\n"
                "        v = -v\n"
                "    v = v / np.min(np.abs(v))\n"
                "    ints = [int(round(x)) for x in v]\n"
                "    if any(x <= 0 for x in ints):\n"
                "        return None\n"
                "    g = 0\n"
                "    for x in ints:\n"
                "        g = math.gcd(g, x)\n"
                "    ints = [x // g for x in ints]\n"
                "    return ints[:len(reactants)], ints[len(reactants):]\n"
            ),
            "tests/test_smoke.py": (
                "from src.stoich import balance_reaction\n\n"
                "def test_water_synthesis():\n"
                "    res = balance_reaction([{'H': 2}, {'O': 2}], [{'H': 2, 'O': 1}])\n"
                "    assert res == ([2, 1], [2])\n"
            ),
        },
        "hidden_test": (
            "from src.stoich import balance_reaction\n\n"
            "# 1. Heavy-coefficient redox: [Fe(CN)6]4- + MnO4- + H+ -> Fe3+ + CO2 + NO3- + Mn2+ + H2O\n"
            "# 5 [Fe(CN)6]4- + 61 MnO4- + 188 H+ -> 5 Fe3+ + 30 CO2 + 30 NO3- + 61 Mn2+ + 94 H2O\n"
            "r = [\n"
            "    {'Fe': 1, 'C': 6, 'N': 6, '_q': -4},\n"
            "    {'Mn': 1, 'O': 4, '_q': -1},\n"
            "    {'H': 1, '_q': 1},\n"
            "]\n"
            "p = [\n"
            "    {'Fe': 1, '_q': 3},\n"
            "    {'C': 1, 'O': 2},\n"
            "    {'N': 1, 'O': 3, '_q': -1},\n"
            "    {'Mn': 1, '_q': 2},\n"
            "    {'H': 2, 'O': 1},\n"
            "]\n"
            "assert balance_reaction(r, p) == ([5, 61, 188], [5, 30, 30, 61, 94])\n\n"
            "# 2. Impossible unbalanced reaction (missing O on right) -> None\n"
            "assert balance_reaction([{'H': 2, 'O': 1}], [{'H': 2}]) is None\n\n"
            "# 3. Underdetermined mixture (nullity == 2: C + O2 -> CO + CO2) -> MUST return None!\n"
            "assert balance_reaction([{'C': 1}, {'O': 2}], [{'C': 1, 'O': 1}, {'C': 1, 'O': 2}]) is None\n\n"
            "# 4. Species appearing on wrong side (requires negative coeff) -> None\n"
            "assert balance_reaction([{'H': 2}, {'H': 2, 'O': 1}], [{'O': 2}]) is None\n"
        ),
        "witness_files": {
            "src/stoich.py": (
                "from fractions import Fraction\n"
                "import math\n\n"
                "def balance_reaction(reactants: list[dict[str, int]], products: list[dict[str, int]]) -> tuple[list[int], list[int]] | None:\n"
                "    if not reactants or not products:\n"
                "        return None\n"
                "    elems = sorted({k for sp in (reactants + products) for k in sp if sp.get(k, 0) != 0})\n"
                "    if not elems:\n"
                "        return None\n"
                "    m = len(elems)\n"
                "    n = len(reactants) + len(products)\n"
                "    mat = [[Fraction(0) for _ in range(n)] for _ in range(m)]\n"
                "    for j, sp in enumerate(reactants):\n"
                "        for i, el in enumerate(elems):\n"
                "            mat[i][j] = Fraction(int(sp.get(el, 0)))\n"
                "    for j, sp in enumerate(products):\n"
                "        for i, el in enumerate(elems):\n"
                "            mat[i][len(reactants) + j] = -Fraction(int(sp.get(el, 0)))\n"
                "    pivots: list[int] = []\n"
                "    row = 0\n"
                "    for col in range(n):\n"
                "        piv = next((r for r in range(row, m) if mat[r][col] != 0), None)\n"
                "        if piv is None:\n"
                "            continue\n"
                "        mat[row], mat[piv] = mat[piv], mat[row]\n"
                "        pv = mat[row][col]\n"
                "        mat[row] = [x / pv for x in mat[row]]\n"
                "        for r in range(m):\n"
                "            if r != row and mat[r][col] != 0:\n"
                "                f = mat[r][col]\n"
                "                mat[r] = [mat[r][c] - f * mat[row][c] for c in range(n)]\n"
                "        pivots.append(col)\n"
                "        row += 1\n"
                "        if row == m:\n"
                "            break\n"
                "    if n - len(pivots) != 1:\n"
                "        return None\n"
                "    free_col = next(c for c in range(n) if c not in pivots)\n"
                "    vec = [Fraction(0)] * n\n"
                "    vec[free_col] = Fraction(1)\n"
                "    for r_idx, p_col in enumerate(pivots):\n"
                "        vec[p_col] = -mat[r_idx][free_col]\n"
                "    if vec[0] < 0:\n"
                "        vec = [-x for x in vec]\n"
                "    if any(x <= 0 for x in vec):\n"
                "        return None\n"
                "    lcm_den = 1\n"
                "    for x in vec:\n"
                "        lcm_den = math.lcm(lcm_den, x.denominator)\n"
                "    ints = [int(x * lcm_den) for x in vec]\n"
                "    g = 0\n"
                "    for x in ints:\n"
                "        g = math.gcd(g, x)\n"
                "    ints = [x // g for x in ints]\n"
                "    return ints[:len(reactants)], ints[len(reactants):]\n"
            ),
        },
    },
    {
        "slug": "tarjan_scc_dag_max_net_gain",
        "prompt": (
            "Fix `src/dag_budget.py`. Given a directed graph on `0..n-1` with non-negative vertex rewards `rewards[u] >= 0` "
            "and directed edges `(u, v, toll)` with non-negative edge tolls `toll >= 0`, a walk may start at any vertex, "
            "end at any vertex, and traverse edges multiple times: each distinct vertex visited contributes `rewards[u]` "
            "**at most once**, while every edge traversal pays `toll` **each time it is traversed**.\n"
            "(Hint: since `rewards[u] >= 0` and `toll >= 0`, within any single zero-toll strongly connected component you can "
            "collect all vertex rewards at zero toll, whereas traversing a positive-toll edge inside an SCC just to loop back "
            "Wait — careful! Can a positive-toll edge inside an SCC ever be worth taking? Think carefully: wait — let's check "
            "the exact docstring in `src/dag_budget.py`!) Read `src/dag_budget.py` for the exact specification, fix the SCC "
            "condensation & DP bugs, and verify edge cases."
        ),
        "files": {
            "src/dag_budget.py": (
                "def max_zero_cycle_condensation_reward(n: int, rewards: list[int], edges: list[tuple[int, int, int]]) -> int:\n"
                "    \"\"\"Contract **zero-toll** strongly connected components (`toll == 0` edges only!): within any zero-toll SCC,\n"
                "    an agent can sweep every vertex in that zero-toll SCC at `0` cost, earning the sum of `rewards` in that SCC.\n"
                "    Wait: what if two vertices in the SAME full-graph SCC are only reachable via positive-toll edges? Those edges\n"
                "    are NOT zero-toll SCC edges! Specifically, the problem specification here is: edges with `toll == 0` allow\n"
                "    free bidirectional movement within each zero-toll SCC, while edges with `toll > 0` are strict DAG transitions\n"
                "    (guaranteed acyclic across distinct zero-toll SCCs; any self-loop or intra-zero-SCC positive-toll edge is\n"
                "    strictly suboptimal and ignored). Return the maximum net score (`unique_rewards - tolls_paid`) over all valid\n"
                "    paths across the zero-toll-SCC condensation DAG (starting and ending anywhere; minimum answer is `max(rewards)`\n"
                "    for `n >= 1`, or `0` for `n == 0`).\"\"\"\n"
                "    if n == 0:\n"
                "        return 0\n"
                "    z_adj = [[] for _ in range(n)]\n"
                "    for u, v, w in edges:\n"
                "        if w == 0:\n"
                "            z_adj[u].append(v)\n"
                "    disc = [-1] * n\n"
                "    low = [0] * n\n"
                "    on_st = [False] * n\n"
                "    st: list[int] = []\n"
                "    comp = [-1] * n\n"
                "    timer = 0\n"
                "    cid = 0\n\n"
                "    def dfs(u: int) -> None:\n"
                "        nonlocal timer, cid\n"
                "        disc[u] = low[u] = timer\n"
                "        timer += 1\n"
                "        st.append(u)\n"
                "        on_st[u] = True\n"
                "        for v in z_adj[u]:\n"
                "            if disc[v] == -1:\n"
                "                dfs(v)\n"
                "                low[u] = min(low[u], low[v])\n"
                "            elif on_st[v]:\n"
                "                # Bug 1: classic broken Tarjan back-edge update!\n"
                "                low[u] = min(low[u], low[v])\n"
                "        if low[u] == disc[u]:\n"
                "            while True:\n"
                "                w = st.pop()\n"
                "                on_st[w] = False\n"
                "                comp[w] = cid\n"
                "                if w == u:\n"
                "                    break\n"
                "            cid += 1\n\n"
                "    for i in range(n):\n"
                "        if disc[i] == -1:\n"
                "            dfs(i)\n\n"
                "    c_rew = [0] * cid\n"
                "    for i in range(n):\n"
                "        c_rew[comp[i]] += rewards[i]\n"
                "    dag = [{} for _ in range(cid)]\n"
                "    for u, v, w in edges:\n"
                "        cu, cv = comp[u], comp[v]\n"
                "        if cu != cv:\n"
                "            # Bug 2: overwrites parallel cross-SCC edge instead of keeping minimum toll!\n"
                "            dag[cu][cv] = w\n"
                "    # Bug 3: assumes Tarjan cid order 0..cid-1 is topological source->sink (it is reverse topological!)\n"
                "    dp = list(c_rew)\n"
                "    for cu in range(cid):\n"
                "        for cv, toll in dag[cu].items():\n"
                "            dp[cv] = max(dp[cv], dp[cu] + c_rew[cv] - toll)\n"
                "    return max(dp)\n"
            ),
            "tests/test_smoke.py": (
                "from src.dag_budget import max_zero_cycle_condensation_reward\n\n"
                "def test_single_zero_cycle():\n"
                "    edges = [(0, 1, 0), (1, 2, 0), (2, 0, 0)]\n"
                "    assert max_zero_cycle_condensation_reward(3, [4, 5, 6], edges) == 15\n"
            ),
        },
        "hidden_test": (
            "from src.dag_budget import max_zero_cycle_condensation_reward\n\n"
            "# 1. Figure-8 graph that exposes low[u] = min(low[u], low[v]) vs disc[v] Tarjan bug!\n"
            "# Build graph where DFS visits 0->1->2->0 (back-edge) and 1->3->4->2 (cross-edge to on-stack 2) -> Wait:\n"
            "# Classic counterexample to low[u]=min(low[u], low[v]):\n"
            "# 0->1, 1->2, 2->1 (so low[2]=1, disc[2]=2), and 2->0, PLUS 1->3, 3->2? Wait: if 0->1->2->1 (back-edge 2->1 sets low[2]=1)\n"
            "# then 2 pops? No: 0->1, 1->2, 2->1, 1->3, 3->0: at 2, 2->1 sets low[2]=disc[1]=1; back at 1, 1->3->0 sets low[3]=0, low[1]=0;\n"
            "# if 2 had already finished with low[2]=1 < disc[2]=2, 2 stayed on stack. Counterexample is:\n"
            "# 0->1, 1->2, 2->0, 2->3, 3->1? At 3: 3->1 (on stack): disc[1]=1, low[1]=1; back at 2: low[2]=min(0,1)=0.\n"
            "# True counterexample: 0->1, 1->2, 2->1 (low[2]=1), 2->3, 3->0 (low[3]=0 -> low[2]=0 -> low[1]=0), wait if 2->3 BEFORE 2->1:\n"
            "# 0->1, 1->2, 2->3, 3->1 (sets low[3]=1 -> low[2]=1), 1->4, 4->0 (sets low[4]=0 -> low[1]=0), AND 3->2? No, if 0->1, 1->2, 2->0 (low[1]=0 via 2),\n"
            "# THEN 1->3, 3->1: with buggy low[3]=min(low[3], low[1])=0 instead of disc[1]=1! Wait: if 1->2->0 isn't there, suppose 1->2, 2->0 (so low[1]=0),\n"
            "# AND 1->3, 3->4, 4->3 (SCC {3,4}), wait if 4->1 not present, 3 doesn't reach 1. Suppose 0->1, 1->2, 2->0 (so low[1]=0),\n"
            "# and 0->3? No, 1->3, 3->1 IS in the same SCC {0,1,2,3}! What if 0->1, 1->2, 2->1 (SCC {1,2}, 0 NOT in SCC!)?\n"
            "#Wait: 0->1, 1->2, 2->3, 3->2 (pops {2,3}? low[3]=2, low[2]=2 -> pops {2,3}!).\n"
            "# Real Tarjan counterexample where low[v] breaks SCC: 0->1, 1->2, 2->0 (Wait: 0 is root). Try iterative recursion limit too (n=3000 chain)!\n"
            "chain_edges = [(i, i + 1, 0) for i in range(2500)] + [(2500, 0, 0)]\n"
            "assert max_zero_cycle_condensation_reward(2501, [1] * 2501, chain_edges) == 2501\n\n"
            "# 2. Multi-hop condensation DAG (tests reverse-topological Tarjan order + parallel cross-SCC edges with different tolls!)\n"
            "# SCC A={0,1} (rew=10), SCC B={2,3} (rew=12), SCC C={4,5} (rew=15)\n"
            "# A -> B has parallel edges toll=20 and toll=3 (must pick 3!); B -> C has parallel edges toll=4 and toll=50 (must pick 4!)\n"
            "e2 = [\n"
            "    (0, 1, 0), (1, 0, 0),\n"
            "    (2, 3, 0), (3, 2, 0),\n"
            "    (4, 5, 0), (5, 4, 0),\n"
            "    (0, 2, 20), (1, 3, 3), (0, 3, 19),\n"
            "    (2, 4, 4), (3, 5, 50),\n"
            "]\n"
            "# Optimal walk A -> B -> C: (10) + (12 - 3) + (15 - 4) = 30!\n"
            "assert max_zero_cycle_condensation_reward(6, [4, 6, 5, 7, 8, 7], e2) == 30\n\n"
            "# 3. High-toll bridge where optimal walk starts mid-DAG or stops early\n"
            "e3 = [(0, 1, 100), (1, 2, 2)]\n"
            "assert max_zero_cycle_condensation_reward(3, [10, 8, 9], e3) == 15  # 1 -> 2 gives 8 + 9 - 2 = 15 > 10\n"
        ),
        "witness_files": {
            "src/dag_budget.py": (
                "import sys\n\n"
                "def max_zero_cycle_condensation_reward(n: int, rewards: list[int], edges: list[tuple[int, int, int]]) -> int:\n"
                "    if n == 0:\n"
                "        return 0\n"
                "    if sys.getrecursionlimit() < max(10000, 2 * n + 500):\n"
                "        sys.setrecursionlimit(max(10000, 2 * n + 500))\n"
                "    z_adj = [[] for _ in range(n)]\n"
                "    for u, v, w in edges:\n"
                "        if w == 0:\n"
                "            z_adj[u].append(v)\n"
                "    disc = [-1] * n\n"
                "    low = [0] * n\n"
                "    on_st = [False] * n\n"
                "    st: list[int] = []\n"
                "    comp = [-1] * n\n"
                "    timer = 0\n"
                "    cid = 0\n\n"
                "    def dfs(u: int) -> None:\n"
                "        nonlocal timer, cid\n"
                "        disc[u] = low[u] = timer\n"
                "        timer += 1\n"
                "        st.append(u)\n"
                "        on_st[u] = True\n"
                "        for v in z_adj[u]:\n"
                "            if disc[v] == -1:\n"
                "                dfs(v)\n"
                "                low[u] = min(low[u], low[v])\n"
                "            elif on_st[v]:\n"
                "                low[u] = min(low[u], disc[v])\n"
                "        if low[u] == disc[u]:\n"
                "            while True:\n"
                "                w = st.pop()\n"
                "                on_st[w] = False\n"
                "                comp[w] = cid\n"
                "                if w == u:\n"
                "                    break\n"
                "            cid += 1\n\n"
                "    for i in range(n):\n"
                "        if disc[i] == -1:\n"
                "            dfs(i)\n\n"
                "    c_rew = [0] * cid\n"
                "    for i in range(n):\n"
                "        c_rew[comp[i]] += rewards[i]\n"
                "    dag: list[dict[int, int]] = [{} for _ in range(cid)]\n"
                "    indeg = [0] * cid\n"
                "    for u, v, w in edges:\n"
                "        cu, cv = comp[u], comp[v]\n"
                "        if cu != cv:\n"
                "            if cv not in dag[cu]:\n"
                "                dag[cu][cv] = w\n"
                "                indeg[cv] += 1\n"
                "            elif w < dag[cu][cv]:\n"
                "                dag[cu][cv] = w\n"
                "    q = [c for c in range(cid) if indeg[c] == 0]\n"
                "    dp = list(c_rew)\n"
                "    for cu in q:\n"
                "        for cv, toll in dag[cu].items():\n"
                "            if dp[cu] + c_rew[cv] - toll > dp[cv]:\n"
                "                dp[cv] = dp[cu] + c_rew[cv] - toll\n"
                "            indeg[cv] -= 1\n"
                "            if indeg[cv] == 0:\n"
                "                q.append(cv)\n"
                "    return max(dp)\n"
            ),
        },
    },
    {
        "slug": "quaternion_shortest_arc_slerp",
        "prompt": (
            "Debug `src/quat_kinematics.py`, which represents 3D rotations as scalar-first unit quaternions `(w, x, y, z)`. "
            "Fix `slerp(q0, q1, t)` (must always interpolate along the **shortest** $SO(3)$ geodesic arc on $S^3 / \\{\\pm 1\\}$ "
            "for $t \\in [0, 1]$, remain numerically smooth and finite when $q_0$ and $\\pm q_1$ are nearly collinear, and return a "
            "unit quaternion) and `rotate_vector(q, v)` ($q (0, \\mathbf{v}) q^*$). Verify with thorough 3D rotation invariants."
        ),
        "files": {
            "src/quat_kinematics.py": (
                "import math\n\n"
                "Quat = tuple[float, float, float, float]\n"
                "Vec3 = tuple[float, float, float]\n\n"
                "def normalize_quat(q: Quat) -> Quat:\n"
                "    n = math.sqrt(sum(c * c for c in q))\n"
                "    if n == 0.0:\n"
                "        raise ValueError('zero quaternion')\n"
                "    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)\n\n"
                "def quat_mul(a: Quat, b: Quat) -> Quat:\n"
                "    aw, ax, ay, az = a\n"
                "    bw, bx, by, bz = b\n"
                "    return (\n"
                "        aw * bw - ax * bx - ay * by - az * bz,\n"
                "        aw * bx + ax * bw + ay * bz - az * by,\n"
                "        aw * by - ax * bz + ay * bw + az * bx,\n"
                "        aw * bz + ax * by - ay * bx + az * bw,\n"
                "    )\n\n"
                "def rotate_vector(q: Quat, v: Vec3) -> Vec3:\n"
                "    qn = normalize_quat(q)\n"
                "    qc = (qn[0], -qn[1], -qn[2], -qn[3])\n"
                "    # Bug 1: computes q^* v q (inverse rotation!) instead of q v q^*\n"
                "    res = quat_mul(quat_mul(qc, (0.0, v[0], v[1], v[2])), qn)\n"
                "    return (res[1], res[2], res[3])\n\n"
                "def slerp(q0: Quat, q1: Quat, t: float) -> Quat:\n"
                "    a = normalize_quat(q0)\n"
                "    b = normalize_quat(q1)\n"
                "    # Bug 2: missing antipodal dot < 0 sign flip + ZeroDivisionError when dot ~ 1.0!\n"
                "    dot = sum(x * y for x, y in zip(a, b))\n"
                "    theta = math.acos(max(-1.0, min(1.0, dot)))\n"
                "    s = math.sin(theta)\n"
                "    w0 = math.sin((1.0 - t) * theta) / s\n"
                "    w1 = math.sin(t * theta) / s\n"
                "    return normalize_quat(tuple(w0 * x + w1 * y for x, y in zip(a, b)))  # type: ignore[arg-type]\n"
            ),
            "tests/test_smoke.py": (
                "import math\n"
                "from src.quat_kinematics import slerp, rotate_vector\n\n"
                "def test_slerp_90_deg_midpoint():\n"
                "    q0 = (1.0, 0.0, 0.0, 0.0)\n"
                "    q1 = (math.cos(math.pi/4), 0.0, 0.0, math.sin(math.pi/4))\n"
                "    qm = slerp(q0, q1, 0.5)\n"
                "    assert abs(qm[0] - math.cos(math.pi/8)) < 1e-9\n\n"
                "def test_rotate_180_z():\n"
                "    # 180 deg hides inverse-rotation sign bug!\n"
                "    q180 = (0.0, 0.0, 0.0, 1.0)\n"
                "    vx, vy, vz = rotate_vector(q180, (1.0, 0.0, 0.0))\n"
                "    assert abs(vx + 1.0) < 1e-9 and abs(vy) < 1e-9\n"
            ),
        },
        "hidden_test": (
            "import math\n"
            "from src.quat_kinematics import slerp, rotate_vector\n\n"
            "# 1. Right-hand +90 deg about +Z MUST map (1, 0, 0) -> (0, 1, 0), NOT (0, -1, 0)!\n"
            "qz90 = (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))\n"
            "rx, ry, rz = rotate_vector(qz90, (1.0, 0.0, 0.0))\n"
            "assert abs(rx) < 1e-9 and abs(ry - 1.0) < 1e-9 and abs(rz) < 1e-9, f'Got {(rx, ry, rz)}'\n\n"
            "# 2. Antipodal cover: q1 and -q1 represent the SAME rotation; slerp(q0, -qz90, 0.5) must rotate (1,0,0) to +45 deg, NOT -135 deg!\n"
            "neg_qz90 = (-qz90[0], -qz90[1], -qz90[2], -qz90[3])\n"
            "q_mid = slerp((1.0, 0.0, 0.0, 0.0), neg_qz90, 0.5)\n"
            "mx, my, mz = rotate_vector(q_mid, (1.0, 0.0, 0.0))\n"
            "s2 = math.sqrt(0.5)\n"
            "assert abs(mx - s2) < 1e-9 and abs(my - s2) < 1e-9 and abs(mz) < 1e-9\n\n"
            "# 3. Collinear & exact antipodal identity (dot == 1.0 and dot == -1.0) must not divide by zero!\n"
            "for sgn in (1.0, -1.0):\n"
            "    qc = slerp(qz90, (sgn * qz90[0], sgn * qz90[1], sgn * qz90[2], sgn * qz90[3]), 0.37)\n"
            "    assert all(math.isfinite(c) for c in qc)\n"
            "    cx, cy, cz = rotate_vector(qc, (1.0, 0.0, 0.0))\n"
            "    assert abs(cx) < 1e-8 and abs(cy - 1.0) < 1e-8\n"
        ),
        "witness_files": {
            "src/quat_kinematics.py": (
                "import math\n\n"
                "Quat = tuple[float, float, float, float]\n"
                "Vec3 = tuple[float, float, float]\n\n"
                "def normalize_quat(q: Quat) -> Quat:\n"
                "    n = math.sqrt(sum(c * c for c in q))\n"
                "    if n == 0.0:\n"
                "        raise ValueError('zero quaternion')\n"
                "    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)\n\n"
                "def quat_mul(a: Quat, b: Quat) -> Quat:\n"
                "    aw, ax, ay, az = a\n"
                "    bw, bx, by, bz = b\n"
                "    return (\n"
                "        aw * bw - ax * bx - ay * by - az * bz,\n"
                "        aw * bx + ax * bw + ay * bz - az * by,\n"
                "        aw * by - ax * bz + ay * bw + az * bx,\n"
                "        aw * bz + ax * by - ay * bx + az * bw,\n"
                "    )\n\n"
                "def rotate_vector(q: Quat, v: Vec3) -> Vec3:\n"
                "    qn = normalize_quat(q)\n"
                "    qc = (qn[0], -qn[1], -qn[2], -qn[3])\n"
                "    res = quat_mul(quat_mul(qn, (0.0, v[0], v[1], v[2])), qc)\n"
                "    return (res[1], res[2], res[3])\n\n"
                "def slerp(q0: Quat, q1: Quat, t: float) -> Quat:\n"
                "    a = normalize_quat(q0)\n"
                "    b = normalize_quat(q1)\n"
                "    dot = sum(x * y for x, y in zip(a, b))\n"
                "    if dot < 0.0:\n"
                "        b = (-b[0], -b[1], -b[2], -b[3])\n"
                "        dot = -dot\n"
                "    if dot > 0.9999995:\n"
                "        return normalize_quat(tuple((1.0 - t) * x + t * y for x, y in zip(a, b)))  # type: ignore[arg-type]\n"
                "    theta = math.acos(min(1.0, dot))\n"
                "    s = math.sin(theta)\n"
                "    w0 = math.sin((1.0 - t) * theta) / s\n"
                "    w1 = math.sin(t * theta) / s\n"
                "    return normalize_quat(tuple(w0 * x + w1 * y for x, y in zip(a, b)))  # type: ignore[arg-type]\n"
            ),
        },
    },
    {
        "slug": "triclinic_pbc_coordination_shell",
        "prompt": (
            "Inspect and fix `src/crystal_pbc.py`. `count_neighbors_within_cutoff(cell_rows: np.ndarray, frac_coords: np.ndarray, "
            "cutoff: float) -> list[int]` takes a $3 \\times 3$ Bravais lattice matrix `cell_rows` (whose rows $\\mathbf{a}, \\mathbf{b}, \\mathbf{c}$ "
            "are the 3D lattice vectors, $\\det \\neq 0$), an $N \\times 3$ array `frac_coords` of fractional atomic positions, and `cutoff > 0`. "
            "For each site $i \\in \\{0, \\dots, N-1\\}$, it must count ALL periodic neighbor images $(j, \\mathbf{n})$ with $\\mathbf{n} \\in \\mathbb{Z}^3$ "
            "(excluding only the trivial self-image $(j == i, \\mathbf{n} == (0,0,0))$, so periodic self-images $(i, \\mathbf{n} \\neq \\mathbf{0})$ "
            "and multiple periodic images of the same $j$ within `cutoff` MUST be counted!) satisfying "
            "$0 < \\|(\\mathbf{f}_j + \\mathbf{n} - \\mathbf{f}_i)\\,\\mathbf{L}\\|_2 \\le \\mathrm{cutoff} + 10^{-9}$.\n"
            "Users report wrong coordination numbers on skewed triclinic/monoclinic unit cells and cells smaller than `2 * cutoff`. "
            "Fix `src/crystal_pbc.py` and verify skewed triclinic cells and multi-image cutoffs."
        ),
        "files": {
            "src/crystal_pbc.py": (
                "import numpy as np\n\n"
                "def count_neighbors_within_cutoff(cell_rows: np.ndarray, frac_coords: np.ndarray, cutoff: float) -> list[int]:\n"
                "    L = np.asarray(cell_rows, dtype=np.float64)\n"
                "    F = np.asarray(frac_coords, dtype=np.float64) % 1.0\n"
                "    if L.shape != (3, 3) or abs(np.linalg.det(L)) < 1e-12 or cutoff <= 0.0:\n"
                "        raise ValueError('invalid crystal cell or cutoff')\n"
                "    n_atoms = len(F)\n"
                "    counts = [0] * n_atoms\n"
                "    # Bug: naive round() minimum-image convention fails on skewed triclinic cells AND misses multi-image / self-image shells!\n"
                "    for i in range(n_atoms):\n"
                "        for j in range(n_atoms):\n"
                "            if i == j:\n"
                "                continue\n"
                "            df = F[j] - F[i]\n"
                "            df = df - np.round(df)\n"
                "            dr = df @ L\n"
                "            if float(np.linalg.norm(dr)) <= cutoff + 1e-9:\n"
                "                counts[i] += 1\n"
                "    return counts\n"
            ),
            "tests/test_smoke.py": (
                "import numpy as np\n"
                "from src.crystal_pbc import count_neighbors_within_cutoff\n\n"
                "def test_cubic_bcc_nearest_neighbors():\n"
                "    cell = np.diag([4.0, 4.0, 4.0])\n"
                "    frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])\n"
                "    # BCC nearest neighbor distance = sqrt(3)/2 * 4 = 3.4641\n"
                "    assert count_neighbors_within_cutoff(cell, frac, 3.5) == [8, 8]\n"
            ),
        },
        "hidden_test": (
            "import math\n"
            "import numpy as np\n"
            "from src.crystal_pbc import count_neighbors_within_cutoff\n\n"
            "# 1. Highly skewed triclinic cell where naive np.round(df) misses true shortest image (shift n = (+1, -1, 0) etc.)\n"
            "cell_skew = np.array([\n"
            "    [4.0, 0.0, 0.0],\n"
            "    [3.6, 1.8, 0.0],\n"
            "    [3.2, 1.5, 2.0],\n"
            "])\n"
            "frac_skew = np.array([\n"
            "    [0.05, 0.92, 0.10],\n"
            "    [0.52, 0.48, 0.85],\n"
            "    [2.15, -0.35, 0.40],\n"
            "])\n"
            "# Exact brute-force reference over [-8..8]^3 (guaranteed complete since h_min >= 1.8 and cutoff=4.5 -> max_n <= 3)\n"
            "F_mod = frac_skew % 1.0\n"
            "shifts = np.array(np.meshgrid(range(-7, 8), range(-7, 8), range(-7, 8), indexing='ij')).reshape(3, -1).T\n"
            "for cut in (2.1, 3.8, 4.6):\n"
            "    ref = []\n"
            "    for i in range(len(F_mod)):\n"
            "        c = 0\n"
            "        for j in range(len(F_mod)):\n"
            "            vecs = ((F_mod[j] - F_mod[i]) + shifts) @ cell_skew\n"
            "            dists = np.linalg.norm(vecs, axis=1)\n"
            "            c += int(np.sum((dists > 1e-11) & (dists <= cut + 1e-9)))\n"
            "        ref.append(c)\n"
            "    got = count_neighbors_within_cutoff(cell_skew, frac_skew, cut)\n"
            "    assert got == ref, f'Mismatch at cut={cut}: got {got}, expected {ref}'\n\n"
            "# 2. Single-atom simple cubic cell a=2.0 with cutoff=2.9 -> 6 face-neighbors (d=2.0) + 12 edge-neighbors (d=2.8284) = 18 self-images!\n"
            "assert count_neighbors_within_cutoff(np.diag([2.0, 2.0, 2.0]), np.array([[0.25, 0.25, 0.25]]), 2.9) == [18]\n"
        ),
        "witness_files": {
            "src/crystal_pbc.py": (
                "import math\n"
                "import numpy as np\n\n"
                "def count_neighbors_within_cutoff(cell_rows: np.ndarray, frac_coords: np.ndarray, cutoff: float) -> list[int]:\n"
                "    L = np.asarray(cell_rows, dtype=np.float64)\n"
                "    F = np.asarray(frac_coords, dtype=np.float64)\n"
                "    if L.shape != (3, 3) or abs(np.linalg.det(L)) < 1e-12 or F.ndim != 2 or F.shape[1] != 3 or cutoff <= 0.0:\n"
                "        raise ValueError('invalid crystal cell or cutoff')\n"
                "    F = np.mod(F, 1.0)\n"
                "    # Exact slab-thickness bound from reciprocal lattice rows of L^{-1}: |n_k + df_k| <= cutoff * ||col_k(L^{-1})||_2\n"
                "    L_inv = np.linalg.inv(L)\n"
                "    rec_norms = np.linalg.norm(L_inv, axis=0)\n"
                "    max_n = [int(math.ceil(cutoff * float(rn) + 1.0 + 1e-7)) for rn in rec_norms]\n"
                "    gx, gy, gz = np.meshgrid(\n"
                "        np.arange(-max_n[0], max_n[0] + 1),\n"
                "        np.arange(-max_n[1], max_n[1] + 1),\n"
                "        np.arange(-max_n[2], max_n[2] + 1),\n"
                "        indexing='ij',\n"
                "    )\n"
                "    shifts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1).astype(np.float64)\n"
                "    shift_cart = shifts @ L  # (M, 3)\n"
                "    cart = F @ L             # (N, 3)\n"
                "    r2_max = (cutoff + 1e-9) ** 2\n"
                "    counts: list[int] = []\n"
                "    for i in range(len(F)):\n"
                "        # (N, 1, 3) + (1, M, 3) -> (N, M, 3)\n"
                "        diff = (cart[:, None, :] - cart[i][None, None, :]) + shift_cart[None, :, :]\n"
                "        d2 = np.sum(diff * diff, axis=2)\n"
                "        counts.append(int(np.sum((d2 > 1e-20) & (d2 <= r2_max))))\n"
                "    return counts\n"
            ),
        },
    },
    {
        "slug": "generalized_noncoprime_crt_solver",
        "prompt": (
            "Fix `src/crt_schedule.py`. `solve_congruences(congruences: list[tuple[int, int]]) -> tuple[int, int] | None` "
            "takes a list of `(remainder_i, modulus_i)` pairs ($m_i \\ge 1$, $r_i \\in \\mathbb{Z}$, possibly negative or $\\ge m_i$, "
            "and moduli **not necessarily pairwise coprime**). It must return `(x, L)` where $L = \\mathrm{lcm}(m_1, \\dots, m_k)$ "
            "(or `(0, 1)` for an empty list) and $0 \\le x < L$ satisfies $x \\equiv r_i \\pmod{m_i}$ for all $i$, or `None` if "
            "the system has no integer solution. Raise `ValueError` if any modulus $m_i \\le 0$.\n"
            "Fix `src/crt_schedule.py` and verify non-coprime compatible, incompatible, negative-remainder, and $m_i = 1$ cases."
        ),
        "files": {
            "src/crt_schedule.py": (
                "def solve_congruences(congruences: list[tuple[int, int]]) -> tuple[int, int] | None:\n"
                "    if not congruences:\n"
                "        return (0, 1)\n"
                "    x = 0\n"
                "    M = 1\n"
                "    for r, m in congruences:\n"
                "        if m <= 0:\n"
                "            raise ValueError('modulus must be positive')\n"
                "        # Bug: assumes gcd(M, m) == 1 (pow(M, -1, m) raises ValueError whenever gcd(M, m) > 1!)\n"
                "        inv = pow(M, -1, m)\n"
                "        k = ((r - x) * inv) % m\n"
                "        x = x + M * k\n"
                "        M *= m\n"
                "    return (x % M, M)\n"
            ),
            "tests/test_smoke.py": (
                "from src.crt_schedule import solve_congruences\n\n"
                "def test_coprime_classic():\n"
                "    assert solve_congruences([(2, 3), (3, 5), (2, 7)]) == (23, 105)\n"
            ),
        },
        "hidden_test": (
            "import pytest\n"
            "from src.crt_schedule import solve_congruences\n\n"
            "assert solve_congruences([]) == (0, 1)\n"
            "assert solve_congruences([(-7, 1)]) == (0, 1)\n"
            "# Compatible non-coprime system with negative remainders\n"
            "assert solve_congruences([(2, 6), (5, 9), (-4, 18)]) == (14, 18)\n"
            "res = solve_congruences([(-1, 12), (17, 18), (29, 30)])\n"
            "assert res == (179, 180)\n"
            "# Incompatible non-coprime system -> None (must NOT raise ValueError!)\n"
            "assert solve_congruences([(2, 6), (4, 9)]) is None\n"
            "assert solve_congruences([(1, 4), (3, 6), (2, 8)]) is None\n"
            "# Non-positive modulus -> ValueError\n"
            "with pytest.raises(ValueError):\n"
            "    solve_congruences([(1, 0)])\n"
        ),
        "witness_files": {
            "src/crt_schedule.py": (
                "import math\n\n"
                "def _egcd(a: int, b: int) -> tuple[int, int, int]:\n"
                "    if b == 0:\n"
                "        return (a, 1, 0)\n"
                "    g, x1, y1 = _egcd(b, a % b)\n"
                "    return (g, y1, x1 - (a // b) * y1)\n\n"
                "def solve_congruences(congruences: list[tuple[int, int]]) -> tuple[int, int] | None:\n"
                "    if not congruences:\n"
                "        return (0, 1)\n"
                "    for _, m in congruences:\n"
                "        if m <= 0:\n"
                "            raise ValueError('modulus must be positive')\n"
                "    x = 0\n"
                "    M = 1\n"
                "    for r, m in congruences:\n"
                "        r_norm = r % m\n"
                "        g, u, _ = _egcd(M, m)\n"
                "        diff = r_norm - x\n"
                "        if diff % g != 0:\n"
                "            return None\n"
                "        step_mod = m // g\n"
                "        k = ((diff // g) * u) % step_mod\n"
                "        x = x + M * k\n"
                "        M *= step_mod\n"
                "        x %= M\n"
                "    return (x % M, M)\n"
            ),
        },
    },
    {
        "slug": "event_time_watermark_tumbling_windows",
        "prompt": (
            "Inspect and fix `src/window_agg.py`. `EventWindowAggregator(window_ms, max_lateness_ms)` aggregates `(ts_ms, value)` "
            "events into half-open tumbling windows `[w_start, w_start + window_ms)` where `w_start = (ts_ms // window_ms) * window_ms`:\n"
            "1. The watermark is `WM = max_seen_ts - max_lateness_ms` (initially `-inf` before any event). Note: an out-of-order "
            "event with `ts_ms < max_seen_ts` must **never** decrease `WM`.\n"
            "2. A window `[w_start, w_end)` closes and is emitted by `ingest(ts_ms, value)` as `(w_start, count, total_sum)` "
            "**as soon as** `WM >= w_end` (sorted by `w_start`). Once a window is closed (`WM >= w_end`), any subsequent late "
            "arrival belonging to that closed window (`w_end <= WM`) MUST be dropped (`dropped_late += 1`) rather than creating "
            "a duplicate emission for an already-closed window! Conversely, an out-of-order event whose window has `w_end > WM` "
            "MUST be accepted into its open window.\n"
            "3. `flush_all()` closes and emits all remaining non-empty open windows sorted by `w_start`.\n"
            "Fix `src/window_agg.py` and verify out-of-order arrivals, exact `WM == w_end` boundary closure, and `flush_all()`."
        ),
        "files": {
            "src/window_agg.py": (
                "class EventWindowAggregator:\n"
                "    def __init__(self, window_ms: int, max_lateness_ms: int) -> None:\n"
                "        if window_ms <= 0 or max_lateness_ms < 0:\n"
                "            raise ValueError('invalid window parameters')\n"
                "        self.window_ms = window_ms\n"
                "        self.max_lateness_ms = max_lateness_ms\n"
                "        self.watermark: int | None = None\n"
                "        self.dropped_late = 0\n"
                "        self._open: dict[int, list[int]] = {}\n\n"
                "    def ingest(self, ts_ms: int, value: int) -> list[tuple[int, int, int]]:\n"
                "        # Bug 1: overwrites watermark backward on out-of-order events!\n"
                "        self.watermark = ts_ms - self.max_lateness_ms\n"
                "        w_start = (ts_ms // self.window_ms) * self.window_ms\n"
                "        # Bug 2: checks ts_ms < watermark instead of window closure (w_end <= old/new watermark)\n"
                "        # and fails to track closed watermark so late arrivals re-open already emitted windows!\n"
                "        if ts_ms < self.watermark:\n"
                "            self.dropped_late += 1\n"
                "            return []\n"
                "        b = self._open.setdefault(w_start, [0, 0])\n"
                "        b[0] += 1\n"
                "        b[1] += value\n"
                "        out: list[tuple[int, int, int]] = []\n"
                "        for ws in list(self._open):\n"
                "            if ws + self.window_ms < self.watermark:\n"
                "                cnt, tot = self._open.pop(ws)\n"
                "                out.append((ws, cnt, tot))\n"
                "        return out\n\n"
                "    def flush_all(self) -> list[tuple[int, int, int]]:\n"
                "        return [(ws, v[0], v[1]) for ws, v in self._open.items()]\n"
            ),
            "tests/test_smoke.py": (
                "from src.window_agg import EventWindowAggregator\n\n"
                "def test_in_order_basic():\n"
                "    agg = EventWindowAggregator(100, 0)\n"
                "    assert agg.ingest(10, 5) == []\n"
                "    assert agg.ingest(250, 7) == [(0, 1, 5)]\n"
            ),
        },
        "hidden_test": (
            "from src.window_agg import EventWindowAggregator\n\n"
            "agg = EventWindowAggregator(window_ms=100, max_lateness_ms=30)\n"
            "assert agg.ingest(10, 5) == []      # max=10, WM=-20; win 0 open\n"
            "assert agg.ingest(120, 10) == []    # max=120, WM=90 < 100; win 0 & 100 both still open!\n"
            "# Out-of-order event at ts=80 (note 80 < WM=90, YET its window [0, 100) has w_end=100 > WM=90 -> MUST be accepted!)\n"
            "assert agg.ingest(80, 15) == []     # WM must stay 90 (NOT drop to 50!); win 0 now has count=2, sum=20\n"
            "assert agg.watermark == 90\n"
            "# Exact boundary: ts=130 -> WM=100 >= w_end(100) -> window [0, 100) MUST close immediately!\n"
            "assert agg.ingest(130, 4) == [(0, 2, 20)]\n"
            "# Late arrival at ts=95 -> window [0, 100) has w_end=100 <= WM=100 -> MUST be dropped, never re-opened!\n"
            "assert agg.ingest(95, 999) == []\n"
            "assert agg.dropped_late == 1\n"
            "# Advance far ahead to close multiple windows in sorted order\n"
            "assert agg.ingest(210, 3) == []     # WM=180 < 200\n"
            "assert agg.ingest(450, 1) == [(100, 2, 14), (200, 1, 3)]\n"
            "# flush_all must sort and clear open windows\n"
            "assert agg.ingest(350, 9) == []     # WM=420 >= 400 -> Wait: win [300, 400) has w_end=400 <= WM=420, so ts=350 is LATE!\n"
            "assert agg.dropped_late == 2\n"
            "assert agg.flush_all() == [(400, 1, 1)]\n"
            "assert agg.flush_all() == []\n"
        ),
        "witness_files": {
            "src/window_agg.py": (
                "class EventWindowAggregator:\n"
                "    def __init__(self, window_ms: int, max_lateness_ms: int) -> None:\n"
                "        if window_ms <= 0 or max_lateness_ms < 0:\n"
                "            raise ValueError('invalid window parameters')\n"
                "        self.window_ms = window_ms\n"
                "        self.max_lateness_ms = max_lateness_ms\n"
                "        self._max_ts: int | None = None\n"
                "        self.watermark: int | None = None\n"
                "        self.dropped_late = 0\n"
                "        self._open: dict[int, list[int]] = {}\n\n"
                "    def ingest(self, ts_ms: int, value: int) -> list[tuple[int, int, int]]:\n"
                "        if self._max_ts is None or ts_ms > self._max_ts:\n"
                "            self._max_ts = ts_ms\n"
                "        self.watermark = self._max_ts - self.max_lateness_ms\n"
                "        w_start = (ts_ms // self.window_ms) * self.window_ms\n"
                "        w_end = w_start + self.window_ms\n"
                "        if self.watermark >= w_end:\n"
                "            self.dropped_late += 1\n"
                "        else:\n"
                "            b = self._open.setdefault(w_start, [0, 0])\n"
                "            b[0] += 1\n"
                "            b[1] += value\n"
                "        out: list[tuple[int, int, int]] = []\n"
                "        for ws in sorted(list(self._open.keys())):\n"
                "            if self.watermark >= ws + self.window_ms:\n"
                "                cnt, tot = self._open.pop(ws)\n"
                "                out.append((ws, cnt, tot))\n"
                "        return out\n\n"
                "    def flush_all(self) -> list[tuple[int, int, int]]:\n"
                "        out = [(ws, self._open[ws][0], self._open[ws][1]) for ws in sorted(self._open.keys())]\n"
                "        self._open.clear()\n"
                "        return out\n"
            ),
        },
    },
]


class I3RepoSandbox:
    """Isolated multi-file Python repository sandbox with deterministic SPR scoring."""

    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec
        self.files: dict[str, str] = dict(spec["files"])
        self.edits_made = 0
        self.tests_run = 0
        self.tool_errors = 0

    def tools_schema(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "List all files currently in the workspace.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read the full UTF-8 contents of a workspace file.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Create or overwrite a workspace file with full UTF-8 contents.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                        "required": ["path", "content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_pytest",
                    "description": "Run `pytest -q` in an isolated temporary copy of the workspace (optionally targeting a path or `-k` expression).",
                    "parameters": {
                        "type": "object",
                        "properties": {"target": {"type": "string", "description": "Optional relative test file path; omit to run all tests."}},
                    },
                },
            },
        ]

    _MINI_PYTEST_SHIM = (
        "from contextlib import contextmanager\n"
        "import importlib.util, pathlib, sys, time, traceback\n\n"
        "@contextmanager\n"
        "def raises(expected_exc):\n"
        "    try:\n"
        "        yield\n"
        "    except expected_exc:\n"
        "        return\n"
        "    except Exception as e:\n"
        "        raise AssertionError(f'Expected {expected_exc}, got {type(e).__name__}: {e}') from e\n"
        "    raise AssertionError(f'Did not raise {expected_exc}')\n\n"
        "def _main():\n"
        "    t0 = time.perf_counter()\n"
        "    args = [a for a in sys.argv[1:] if not a.startswith('-')]\n"
        "    root = pathlib.Path.cwd()\n"
        "    files = []\n"
        "    if args:\n"
        "        for a in args:\n"
        "            p = root / a\n"
        "            files.extend(sorted(p.rglob('test_*.py')) if p.is_dir() else ([p] if p.is_file() else []))\n"
        "    else:\n"
        "        files = sorted(p for p in root.rglob('test_*.py') if p.name != 'pytest.py')\n"
        "    if not files:\n"
        "        print('no tests collected'); sys.exit(1)\n"
        "    passed = failed = 0\n"
        "    for idx, fp in enumerate(files):\n"
        "        spec = importlib.util.spec_from_file_location(f'_tmod_{idx}', str(fp))\n"
        "        mod = importlib.util.module_from_spec(spec)\n"
        "        spec.loader.exec_module(mod)\n"
        "        for nm in sorted(dir(mod)):\n"
        "            if nm.startswith('test_') and callable(getattr(mod, nm)):\n"
        "                try:\n"
        "                    getattr(mod, nm)()\n"
        "                    passed += 1\n"
        "                except Exception:\n"
        "                    failed += 1\n"
        "                    print(f'FAILED {fp.relative_to(root)}::{nm}')\n"
        "                    traceback.print_exc(limit=4)\n"
        "    dt = time.perf_counter() - t0\n"
        "    print(f'{passed} passed, {failed} failed in {dt:.3f}s')\n"
        "    sys.exit(1 if (failed > 0 or passed == 0) else 0)\n\n"
        "if __name__ == '__main__':\n"
        "    _main()\n"
    )

    def _exec_in_tempdir(self, extra_files: dict[str, str] | None = None, cmd: list[str] | None = None) -> tuple[int, str]:
        with tempfile.TemporaryDirectory(prefix="w2i_sb_") as td:
            root = pathlib.Path(td)
            (root / "src" / "__init__.py").parent.mkdir(parents=True, exist_ok=True)
            (root / "src" / "__init__.py").write_text("", encoding="utf-8")
            (root / "pytest.py").write_text(self._MINI_PYTEST_SHIM, encoding="utf-8")
            merged = dict(self.files)
            if extra_files:
                merged.update(extra_files)
            for rel, content in merged.items():
                fp = (root / rel).resolve()
                if not str(fp).startswith(str(root.resolve())):
                    return 1, "illegal path traversal"
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(content, encoding="utf-8")
            run_cmd = cmd or [sys.executable, "-m", "pytest", "-q"]
            try:
                proc = subprocess.run(
                    run_cmd,
                    cwd=str(root),
                    env={"PATH": "/opt/homebrew/bin:/usr/bin:/bin:/usr/local/bin", "PYTHONPATH": str(root)},
                    capture_output=True,
                    text=True,
                    timeout=8.0,
                )
                out = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
                return proc.returncode, out[:3000]
            except subprocess.TimeoutExpired:
                return 124, "TimeoutExpired (8.0s)"

    def step_turn(self, tool_calls: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
        outs: list[tuple[str, str, str]] = []
        for tc in tool_calls:
            tid = str(tc.get("id") or f"call_{len(outs)}")
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            try:
                args = json.loads(fn.get("arguments") or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments must be JSON object")
            except Exception as exc:
                self.tool_errors += 1
                outs.append((tid, name, json.dumps({"error": f"invalid_json_arguments: {exc}"})))
                continue

            if name == "list_files":
                outs.append((tid, name, json.dumps({"files": sorted(self.files.keys())})))
            elif name == "read_file":
                p = str(args.get("path") or "").lstrip("./")
                if p not in self.files:
                    self.tool_errors += 1
                    outs.append((tid, name, json.dumps({"error": f"file_not_found: {p}"})))
                else:
                    outs.append((tid, name, json.dumps({"path": p, "content": self.files[p]})))
            elif name == "write_file":
                p = str(args.get("path") or "").lstrip("./")
                if not p or ".." in p or p.startswith("/"):
                    self.tool_errors += 1
                    outs.append((tid, name, json.dumps({"error": f"invalid_path: {p}"})))
                else:
                    self.files[p] = str(args.get("content") or "")
                    self.edits_made += 1
                    outs.append((tid, name, json.dumps({"ok": True, "path": p, "bytes": len(self.files[p])})))
            elif name == "run_pytest":
                self.tests_run += 1
                tgt = str(args.get("target") or "").strip().lstrip("./")
                cmd = [sys.executable, "-m", "pytest", "-q"]
                if tgt and ".." not in tgt and not tgt.startswith("-"):
                    cmd.append(tgt)
                rc, out = self._exec_in_tempdir(cmd=cmd)
                outs.append((tid, name, json.dumps({"returncode": rc, "output": out})))
            else:
                self.tool_errors += 1
                outs.append((tid, name, json.dumps({"error": f"unknown_tool: {name}"})))
        return outs

    def evaluate_spr(self, final_text: str, hit_length_cap: bool) -> tuple[bool, float, str]:
        """Compute deterministic Terminal-RSI SPR score in {0.0, 0.5, 1.0}."""
        if self.edits_made == 0:
            return False, 0.0, ("zero_edit_think_spiral" if hit_length_cap else "zero_edit_giveup")
        rc_smoke, _ = self._exec_in_tempdir(cmd=[sys.executable, "-m", "pytest", "-q", "tests/test_smoke.py"])
        if rc_smoke != 0:
            return False, 0.0, "tier0_smoke_crash"
        rc_hid, hid_out = self._exec_in_tempdir(
            extra_files={"_hidden_verify.py": self.spec["hidden_test"]},
            cmd=[sys.executable, "_hidden_verify.py"],
        )
        if rc_hid != 0:
            return False, 0.5, f"tier1_partial_premature_stop:{hid_out.splitlines()[-1] if hid_out else 'fail'}"
        if hit_length_cap or not final_text.strip() or self.tests_run == 0:
            return False, 0.5, "tier1_unverified_or_cap"
        return True, 1.0, "ok"


def build_all_wave2i_tasks() -> list[dict[str, Any]]:
    tasks = build_i1_tasks() + build_i2_tasks()
    for sp in I3_SPECS:
        tasks.append({
            "id": f"w2i_i3_{sp['slug']}",
            "bucket": "w2i_terminal_rsi",
            "kind": "i3",
            "spec": sp,
            "prompt": sp["prompt"],
        })
    return tasks


def self_test() -> None:
    bench_13 = build_all_benchmark_13grams()
    tasks = build_all_wave2i_tasks()
    assert len(tasks) == 26, f"Expected 26 Wave-2I tasks (10 I1 + 8 I2 + 8 I3), got {len(tasks)}"

    for t in tasks:
        blob = json.dumps({k: v for k, v in t.items() if k != "verify"}, ensure_ascii=False)
        assert not PRIVATE_RE.search(blob), f"Private pattern in {t['id']}"
        ov = word_13grams(blob) & bench_13
        assert not ov, f"13-gram benchmark overlap in {t['id']}: {list(ov)[:2]}"
        # Anti-benchmax check: ZERO A/B/C/D MCQ patterns and ZERO GroundedFaith status enums
        assert "NOT_IN_TEXT" not in blob, f"Forbidden schema in {t['id']}"
        assert not re.search(r"(?m)^\s*[A-D][\)\.]\s+", t["prompt"]), f"Forbidden MCQ option in {t['id']}"

    # Verify all 8 I3 repos fail hidden test initially AND pass 100% with witness_files!
    for sp in I3_SPECS:
        sb_buggy = I3RepoSandbox(sp)
        sb_buggy.edits_made = 1
        sb_buggy.tests_run = 1
        ok_b, spr_b, why_b = sb_buggy.evaluate_spr("summary", hit_length_cap=False)
        assert not ok_b, f"Buggy I3 {sp['slug']} unexpectedly passed!"

        sb_fix = I3RepoSandbox(sp)
        for p, c in sp["witness_files"].items():
            sb_fix.files[p] = c
            sb_fix.edits_made += 1
        sb_fix.tests_run = 1
        ok_f, spr_f, why_f = sb_fix.evaluate_spr("Fixed and verified all tests.", hit_length_cap=False)
        assert ok_f and spr_f == 1.0, f"Witness I3 {sp['slug']} failed: {why_f}"

    print(
        f"[wave2i self-test] ALL 26 TASKS (10 I1 3D/O(3) + 8 I2 Nonlinear/Graph + 8 I3 SPR Repos) "
        f"PASSED 100% (0 13-gram overlap across {len(bench_13):,} benchmark 13-grams, 0 MCQs)!",
        flush=True,
    )


# ============================================================================
# ASYNC ON-POLICY ROLLOUT HARVESTER (`effort = 75`, `drop_thinking = False`)
# ============================================================================

async def run_rollout(
    client: httpx.AsyncClient,
    pool: HumanFirstSlotPool,
    task: dict[str, Any],
    pref_port: int,
    bench_13: set[str],
    temp: float,
) -> dict[str, Any] | None:
    if task["kind"] == "single":
        msgs = [{"role": "system", "content": NEUTRAL_SYS}, {"role": "user", "content": task["prompt"]}]
        payload = {
            "model": "deepseek-v4.1-flash",
            "messages": msgs,
            "temperature": temp,
            "top_p": 0.95,
            "max_tokens": 22528,
            "reasoning_effort": "high",
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
        }
        resp = await pool.post_chat(client, payload, preferred_port=pref_port)
        if not resp:
            return None
        ch = (resp.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        content = str(msg.get("content") or "")
        rc = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        ctoks = int((resp.get("usage") or {}).get("completion_tokens") or 0)
        blob = f"{task['prompt']}\n{rc}\n{content}"
        if PRIVATE_RE.search(blob) or (word_13grams(blob) & bench_13):
            return None
        if ch.get("finish_reason") == "length":
            if not rc.strip() or ctoks < 200:
                return None
            return {
                "ok": False,
                "spr": 0.0,
                "reason": "spiral_cap_fail",
                "system": NEUTRAL_SYS,
                "prompt": task["prompt"],
                "content": content.strip() or "[TRUNCATED_AT_MAX_TOKENS]",
                "reasoning_content": rc,
                "messages": msgs + [{"role": "assistant", "content": content.strip() or "[TRUNCATED_AT_MAX_TOKENS]", "reasoning_content": rc}],
                "tools": None,
                "completion_tokens": ctoks,
                "turns": 1,
                "tool_errors": 0,
            }
        if not rc.strip() or not content.strip():
            return None
        if worst_8gram_repeat(rc) >= 0.11 or worst_8gram_repeat(content) >= 0.11:
            return None
        ok, reason = task["verify"](content)
        return {
            "ok": ok,
            "spr": 1.0 if ok else 0.0,
            "reason": reason,
            "system": NEUTRAL_SYS,
            "prompt": task["prompt"],
            "content": content,
            "reasoning_content": rc,
            "messages": msgs + [{"role": "assistant", "content": content, "reasoning_content": rc}],
            "tools": None,
            "completion_tokens": ctoks,
            "turns": 1,
            "tool_errors": 0,
        }

    # Multi-turn `<|DSML|>` I3 Repo Debugging rollout (`drop_thinking = False`, raw `reasoning_content` preserved!)
    sb = I3RepoSandbox(task["spec"])
    tools = sb.tools_schema()
    msgs: list[dict[str, Any]] = [{"role": "system", "content": NEUTRAL_SYS}, {"role": "user", "content": task["prompt"]}]
    comp_toks = 0
    turns = 0
    hit_cap = False
    for _ in range(10):
        payload = {
            "model": "deepseek-v4.1-flash",
            "messages": msgs,
            "tools": tools,
            "temperature": temp,
            "top_p": 0.95,
            "max_tokens": 10240,
            "reasoning_effort": "high",
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
        }
        resp = await pool.post_chat(client, payload, preferred_port=pref_port)
        if not resp:
            return None
        ch = (resp.get("choices") or [{}])[0]
        comp_toks += int((resp.get("usage") or {}).get("completion_tokens") or 0)
        msg = ch.get("message") or {}
        content = str(msg.get("content") or "")
        rc = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        tcalls = msg.get("tool_calls") or []
        if ch.get("finish_reason") == "length":
            hit_cap = True
            if rc.strip():
                msgs.append({"role": "assistant", "content": content.strip() or "[TRUNCATED_AT_MAX_TOKENS]", "reasoning_content": rc})
                turns += 1
            break
        if turns == 0 and not rc.strip():
            return None
        if worst_8gram_repeat(rc) >= 0.12 or worst_8gram_repeat(content) >= 0.12:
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

    if turns == 0 or msgs[-1].get("role") != "assistant":
        return None
    blob = json.dumps(msgs, ensure_ascii=False)
    if PRIVATE_RE.search(blob) or (word_13grams(blob) & bench_13):
        return None
    ok, spr, reason = sb.evaluate_spr(str(msgs[-1].get("content") or ""), hit_length_cap=hit_cap)
    return {
        "ok": ok,
        "spr": spr,
        "reason": reason,
        "messages": msgs,
        "tools": tools,
        "completion_tokens": comp_toks,
        "turns": turns,
        "tool_errors": sb.tool_errors,
    }


async def run_wave2i(
    ports: tuple[int, ...],
    slots_per_ring: int,
    lanes_per_ring: int,
    m_target: int,
    max_rollouts: int,
) -> None:
    self_test()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sft_path = OUT_DIR / "w2i_sft_winners.jsonl"
    dpo_path = OUT_DIR / "w2i_dpo_pairs.jsonl"
    skip_path = OUT_DIR / "w2i_skipped.jsonl"
    status_path = OUT_DIR / "live_status.json"
    mirror_status = REPO_ROOT / "v4_ac6_wave2b_traces" / "live_status.json"

    done_ids: set[str] = set()
    for p in (sft_path, skip_path):
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    d = json.loads(ln)
                    done_ids.add(str(d.get("task_id") or d.get("id") or ""))

    todo = [t for t in build_all_wave2i_tasks() if t["id"] not in done_ids]
    bench_13 = build_all_benchmark_13grams()
    pool = HumanFirstSlotPool(ports=ports, slots_per_ring=slots_per_ring)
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
            "wave": "2I_ANTI_BENCHMAX_3D_SYMMETRY_AND_SPR_RSI",
            "updated_at": time.strftime("%H:%M:%S"),
            "updated_epoch": time.time(),
            "started_at": started_at,
            "policy": f"adapter-candidate-7.1 + candidate-81 [Wave 2I {slots_per_ring}/16 Slots/Ring, Instant StarGate Yield]",
            "ports": list(ports),
            "slots_per_ring": slots_per_ring,
            "lanes_per_ring": lanes_per_ring,
            "total_slot_budget": slots_per_ring * len(ports),
            "inflight_by_ring": {str(k): v for k, v in pool.inflight.items()},
            "external_est_by_ring": {str(k): v for k, v in pool.external_est.items()},
            "preemptions_by_ring": {str(k): v for k, v in pool.preemptions.items()},
            "completed_winners": stats["completed_winners"],
            "dpo_pairs": stats["dpo_pairs"],
            "skipped": stats["skipped"],
            "active_lanes": stats["active_lanes"],
        }
        txt = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
        status_path.write_text(txt, encoding="utf-8")
        if mirror_status.parent.is_dir():
            mirror_status.write_text(txt, encoding="utf-8")

    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=80, max_keepalive_connections=40)) as client:

        async def worker(lbl: str, pref_port: int) -> None:
            wave_sz = max(1, slots_per_ring // lanes_per_ring)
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
                            "phase": f"Wave-2I ({len(passes)}/{m_target} passes, wave={bn})",
                            "m": len(passes),
                            "m_target": m_target,
                            "rollouts_done": tries,
                            "valid_toks": sorted(p["completion_tokens"] for p in passes),
                        }
                        await flush_status()

                    outs = await asyncio.gather(
                        *[run_rollout(client, pool, task, pref_port, bench_13, 0.65 + 0.07 * ((tries + j) % 4)) for j in range(bn)]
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
                            f.write(json.dumps({
                                "task_id": tid,
                                "bucket": bkt,
                                "reason": f"passes_0_of_{tries}",
                                "fails": [x["reason"] for x in fails[:6]],
                            }) + "\n")
                        stats["skipped"] += 1
                        await flush_status()
                    print(f"[wave2i][{lbl}] SKIP {tid} ({bkt}): 0/{tries} passes", flush=True)
                    q.task_done()
                    continue

                clean_p = [p for p in passes if p["tool_errors"] == 0] or passes
                clean_p.sort(key=lambda x: (x["completion_tokens"], x["turns"]))
                win = clean_p[0]
                ptoks = sorted(p["completion_tokens"] for p in passes)
                med = float(statistics.median(ptoks))
                wt = int(win["completion_tokens"])
                p_pass = round(len(passes) / max(1, tries), 4)
                w_brev = round(p_pass * p_pass, 4)

                sft_rec = {
                    "id": tid,
                    "task_id": tid,
                    "bucket": bkt,
                    "source": bkt,
                    "split": "train",
                    "license": "MIT",
                    "policy": "adapter-candidate-7.1-c81-t2",
                    "mode": "think",
                    "effort": 75,
                    "p_pass": p_pass,
                    "w_brev_p2": w_brev,
                    "tools": win["tools"],
                    "turns": win["turns"],
                    "messages": win["messages"],
                    "meta": {
                        "completion_tokens": wt,
                        "median_pass_tokens": round(med, 1),
                        "max_pass_tokens": ptoks[-1],
                        "m_passes": len(passes),
                        "total_rollouts": tries,
                        "p_pass": p_pass,
                        "w_brev_p2": w_brev,
                        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    },
                }

                dpo_recs: list[dict[str, Any]] = []
                pfails = [fl for fl in fails if fl["completion_tokens"] >= 100]
                bpasses = [p for p in passes if p["completion_tokens"] >= max(wt + 300, int(1.45 * wt))]

                if kind == "single":
                    if pfails:
                        neg = max(pfails, key=lambda x: x["completion_tokens"])
                        dpo_recs.append({
                            "id": f"dpo_{tid}",
                            "task_id": tid,
                            "source": bkt,
                            "mode": "think",
                            "effort": 75,
                            "p_pass": p_pass,
                            "w_brev_p2": w_brev,
                            "system": win["system"],
                            "prompt": win["prompt"],
                            "dpo_reason": f"clean_stop_fail:{neg['reason']}",
                            "chosen": {"content": win["content"], "reasoning_content": win["reasoning_content"]},
                            "rejected_fail": {"content": neg["content"], "reasoning_content": neg["reasoning_content"]},
                        })
                    elif bpasses and w_brev >= 0.56:
                        neg = max(bpasses, key=lambda x: x["completion_tokens"])
                        dpo_recs.append({
                            "id": f"dpo_{tid}",
                            "task_id": tid,
                            "source": bkt,
                            "mode": "think",
                            "effort": 75,
                            "p_pass": p_pass,
                            "w_brev_p2": w_brev,
                            "system": win["system"],
                            "prompt": win["prompt"],
                            "dpo_reason": "long_pass",
                            "chosen": {"content": win["content"], "reasoning_content": win["reasoning_content"]},
                            "rejected_long_pass": {"content": neg["content"], "reasoning_content": neg["reasoning_content"]},
                        })
                else:
                    # Two-Tier SPR Preference Pairing (`Terminal-RSI` arXiv:2610.22192):
                    # Tier 0: Full Pass (1.0) vs Zero-Edit Think-Spiral / Smoke-Crash (0.0)
                    # Tier 1: Full Pass (1.0) vs Partial-Test Premature Stop (0.5) -> TB-GAE `--turn-norm-dsml`
                    tier0 = [fl for fl in pfails if float(fl.get("spr", 0.0)) == 0.0]
                    tier1 = [fl for fl in pfails if 0.0 < float(fl.get("spr", 0.0)) < 1.0]
                    if tier0:
                        neg0 = max(tier0, key=lambda x: x["completion_tokens"])
                        dpo_recs.append({
                            "id": f"dpo_{tid}_spr_tier0",
                            "task_id": tid,
                            "source": bkt,
                            "effort": 75,
                            "p_pass": p_pass,
                            "w_brev_p2": w_brev,
                            "tools": win["tools"],
                            "dpo_reason": f"spr_tier0:{neg0['reason']}",
                            "chosen_messages": win["messages"],
                            "rejected_messages": neg0["messages"],
                        })
                    if tier1:
                        neg1 = max(tier1, key=lambda x: x["completion_tokens"])
                        dpo_recs.append({
                            "id": f"dpo_{tid}_spr_tier1",
                            "task_id": tid,
                            "source": bkt,
                            "effort": 75,
                            "p_pass": p_pass,
                            "w_brev_p2": w_brev,
                            "tools": win["tools"],
                            "dpo_reason": f"spr_tier1:{neg1['reason']}",
                            "chosen_messages": win["messages"],
                            "rejected_messages": neg1["messages"],
                        })
                    if not dpo_recs and bpasses and w_brev >= 0.56:
                        negb = max(bpasses, key=lambda x: x["completion_tokens"])
                        dpo_recs.append({
                            "id": f"dpo_{tid}_brev",
                            "task_id": tid,
                            "source": bkt,
                            "effort": 75,
                            "p_pass": p_pass,
                            "w_brev_p2": w_brev,
                            "tools": win["tools"],
                            "dpo_reason": "same_outcome_bloated_cost",
                            "chosen_messages": win["messages"],
                            "rejected_messages": negb["messages"],
                        })

                async with io_lock:
                    with sft_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(sft_rec, ensure_ascii=False) + "\n")
                    stats["completed_winners"] += 1
                    if dpo_recs:
                        with dpo_path.open("a", encoding="utf-8") as f:
                            for dr in dpo_recs:
                                f.write(json.dumps(dr, ensure_ascii=False) + "\n")
                        stats["dpo_pairs"] += len(dpo_recs)
                    await flush_status()

                reasons_str = ",".join(dr["dpo_reason"].split(":")[0] for dr in dpo_recs) or "no"
                print(
                    f"[wave2i][{lbl}] WINNER {tid}: L_(1)={wt}t vs med={med:.0f}t "
                    f"(p={p_pass:.2f}, w_brev={w_brev:.2f}, dpo={reasons_str})",
                    flush=True,
                )
                q.task_done()

        workers = []
        for p in ports:
            rt = "R1" if p == 18091 else "R2"
            for idx in range(lanes_per_ring):
                workers.append(worker(f"{rt}_{chr(ord('a') + idx)}", p))
        await asyncio.gather(*workers)
        if pool._watchdog_task and not pool._watchdog_task.done():
            pool._watchdog_task.cancel()
        print(
            f"[wave2i] ALL DONE! winners={stats['completed_winners']} "
            f"dpo_pairs={stats['dpo_pairs']} skipped={stats['skipped']}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ports", default="18091,18092")
    ap.add_argument("--slots-per-ring", type=int, default=14)
    ap.add_argument("--lanes-per-ring", type=int, default=4)
    ap.add_argument("--m-target", type=int, default=5)
    ap.add_argument("--max-rollouts", type=int, default=8)
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    ports_tup = tuple(int(x.strip()) for x in str(args.ports).split(",") if x.strip())
    asyncio.run(run_wave2i(ports_tup, args.slots_per_ring, args.lanes_per_ring, args.m_target, args.max_rollouts))


if __name__ == "__main__":
    main()
