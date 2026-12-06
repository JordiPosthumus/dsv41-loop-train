#!/usr/bin/env python3
"""Paired Statistical Significance & Continuous Efficiency Analysis for Loop Benchmarks.

Addresses small-N Pass@1 variance by reporting:
  1. Wilson 95% CI for each arm's Pass@1 rate.
  2. Exact two-sided McNemar test on paired discordant outcomes (b = B wins, c = A wins).
  3. 10,000-resample paired bootstrap 95% CI for Pass@1 delta (B - A).
  4. High-power paired continuous metrics:
     - Tokens-to-solve ratio & delta on mutually solved items (B - A, B / A)
     - Mean & median completion token savings across ALL items
     - Accuracy at equal token budgets (e.g., <= 16k, <= 32k, <= 64k)
     - Paired tool-error delta & turn-count delta (for agentic benchmarks)

Works on LiveCodeBench (`results.regraded.jsonl` / `results.jsonl`) AND `dsh_hermes_bench`
(`*_summary.json` / `*_traces.jsonl`) AND `Agentic19` (`results.jsonl`).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) * 0.5^n * 2
    p_tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * p_tail)


def paired_bootstrap_ci(
    vals_a: list[float],
    vals_b: list[float],
    stat: str = "mean_diff",
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    n = len(vals_a)
    if n == 0:
        return {"point": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_two_sided": 1.0}
    rng = random.Random(seed)

    def _compute(xs: list[float], ys: list[float]) -> float:
        if stat == "mean_diff":
            return statistics.mean(ys) - statistics.mean(xs)
        if stat == "median_diff":
            return statistics.median(ys) - statistics.median(xs)
        if stat == "ratio":
            mx = statistics.mean(xs)
            return (statistics.mean(ys) / mx) if mx != 0 else 0.0
        if stat == "geom_ratio":
            return math.exp(statistics.mean(math.log(max(1.0, y) / max(1.0, x)) for x, y in zip(xs, ys)))
        if stat == "median_item_ratio":
            return statistics.median(y / max(1.0, x) for x, y in zip(xs, ys))
        raise ValueError(stat)

    pt = _compute(vals_a, vals_b)
    samples: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        xs = [vals_a[i] for i in idxs]
        ys = [vals_b[i] for i in idxs]
        samples.append(_compute(xs, ys))
    samples.sort()
    lo = samples[int(0.025 * n_boot)]
    hi = samples[min(n_boot - 1, int(0.975 * n_boot))]
    null_val = 1.0 if stat in ("ratio", "geom_ratio", "median_item_ratio") else 0.0
    ge = sum(1 for s in samples if s >= null_val) / n_boot
    le = sum(1 for s in samples if s <= null_val) / n_boot
    p2 = min(1.0, 2.0 * min(ge, le))
    return {"point": round(pt, 6), "ci_lo": round(lo, 6), "ci_hi": round(hi, 6), "p_two_sided": round(p2, 4)}


def load_items(path: Path) -> dict[str, dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    items: list[dict[str, Any]] = []
    if path.suffix == ".json":
        obj = json.loads(raw)
        if isinstance(obj, dict) and isinstance(obj.get("items"), list):
            items = obj["items"]
        elif isinstance(obj, list):
            items = obj
    else:
        items = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
    out: dict[str, dict[str, Any]] = {}
    for idx, r in enumerate(items):
        key = str(r.get("question_id") or r.get("task_id") or r.get("id") or "")
        if not key:
            raise ValueError(f"Keyless benchmark item at index {idx} in {path}")
        if key in out:
            raise ValueError(f"Duplicate item ID {key!r} in {path}")
        out[key] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired McNemar + Bootstrap CI comparison between two benchmark arms")
    ap.add_argument("--arm-a", required=True, help="Baseline results file (JSONL or summary JSON)")
    ap.add_argument("--arm-b", required=True, help="Candidate results file (JSONL or summary JSON)")
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--ids", default="", help="Optional newline/comma-separated subset of item IDs (file path or inline list)")
    ap.add_argument("--allow-mismatch", action="store_true", help="Allow intersecting unequal item sets without failing")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--budgets", default="8192,16384,32768,65536", help="Comma-separated token budgets for equal-budget accuracy")
    ap.add_argument("--out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    a_map = load_items(Path(args.arm_a))
    b_map = load_items(Path(args.arm_b))
    if args.ids:
        id_path = Path(args.ids)
        raw_ids = id_path.read_text(encoding="utf-8") if id_path.is_file() else args.ids
        sub = {x.strip() for x in raw_ids.replace(",", "\n").splitlines() if x.strip()}
        missing_a = sorted(sub - set(a_map))
        missing_b = sorted(sub - set(b_map))
        if missing_a or missing_b:
            raise SystemExit(f"Subset --ids missing from arms: missing_a={missing_a[:5]} missing_b={missing_b[:5]}")
        common = sorted(sub)
    else:
        if set(a_map) != set(b_map) and not args.allow_mismatch:
            only_a = sorted(set(a_map) - set(b_map))[:5]
            only_b = sorted(set(b_map) - set(a_map))[:5]
            raise SystemExit(f"Mismatched item IDs between arms (pass --allow-mismatch to intersect): only_a={only_a} only_b={only_b}")
        common = sorted(set(a_map) & set(b_map))
    if not common:
        raise SystemExit("No overlapping item IDs between arm A and arm B")

    pa = [1.0 if a_map[k].get("passed") else 0.0 for k in common]
    pb = [1.0 if b_map[k].get("passed") else 0.0 for k in common]
    na_pass = int(sum(pa))
    nb_pass = int(sum(pb))
    n = len(common)
    both_pass = sum(1 for x, y in zip(pa, pb) if x == 1 and y == 1)
    b_only = sum(1 for x, y in zip(pa, pb) if x == 0 and y == 1)
    a_only = sum(1 for x, y in zip(pa, pb) if x == 1 and y == 0)
    both_fail = sum(1 for x, y in zip(pa, pb) if x == 0 and y == 0)

    tok_a = [float(a_map[k].get("completion_tokens") or 0) for k in common]
    tok_b = [float(b_map[k].get("completion_tokens") or 0) for k in common]

    mut_ids = [k for k in common if a_map[k].get("passed") and b_map[k].get("passed")]
    mut_tok_a = [float(a_map[k].get("completion_tokens") or 0) for k in mut_ids]
    mut_tok_b = [float(b_map[k].get("completion_tokens") or 0) for k in mut_ids]

    budgets = [int(x) for x in args.budgets.split(",") if x.strip()]
    at_budget: dict[str, Any] = {}
    for b in budgets:
        ba = [1.0 if (a_map[k].get("passed") and (a_map[k].get("completion_tokens") or 0) <= b) else 0.0 for k in common]
        bb = [1.0 if (b_map[k].get("passed") and (b_map[k].get("completion_tokens") or 0) <= b) else 0.0 for k in common]
        b_win_bud = sum(1 for x, y in zip(ba, bb) if x == 0 and y == 1)
        a_win_bud = sum(1 for x, y in zip(ba, bb) if x == 1 and y == 0)
        at_budget[str(b)] = {
            f"{args.label_a}_pass": int(sum(ba)),
            f"{args.label_b}_pass": int(sum(bb)),
            "delta_pp": round(100.0 * (sum(bb) - sum(ba)) / n, 2),
            "mcnemar_exact_p": round(mcnemar_exact_p(b_win_bud, a_win_bud), 4),
            "bootstrap_delta": paired_bootstrap_ci(ba, bb, "mean_diff", n_boot=args.n_boot),
        }

    report: dict[str, Any] = {
        "n_paired": n,
        "arm_a": {
            "label": args.label_a,
            "pass": na_pass,
            "rate": round(na_pass / n, 4),
            "wilson_95_ci": [round(x, 4) for x in wilson_ci(na_pass, n)],
            "mean_tokens": round(statistics.mean(tok_a), 1),
            "median_tokens": round(statistics.median(tok_a), 1),
        },
        "arm_b": {
            "label": args.label_b,
            "pass": nb_pass,
            "rate": round(nb_pass / n, 4),
            "wilson_95_ci": [round(x, 4) for x in wilson_ci(nb_pass, n)],
            "mean_tokens": round(statistics.mean(tok_b), 1),
            "median_tokens": round(statistics.median(tok_b), 1),
        },
        "paired_pass_at_1": {
            "both_pass": both_pass,
            "b_wins_a_loses": b_only,
            "a_wins_b_loses": a_only,
            "both_fail": both_fail,
            "mcnemar_exact_p": round(mcnemar_exact_p(b_only, a_only), 4),
            "bootstrap_delta": paired_bootstrap_ci(pa, pb, "mean_diff", n_boot=args.n_boot),
        },
        "paired_tokens_all": {
            "mean_diff_b_minus_a": paired_bootstrap_ci(tok_a, tok_b, "mean_diff", n_boot=args.n_boot),
            "ratio_b_over_a": paired_bootstrap_ci(tok_a, tok_b, "ratio", n_boot=args.n_boot),
            "geom_ratio_b_over_a": paired_bootstrap_ci(tok_a, tok_b, "geom_ratio", n_boot=args.n_boot),
            "median_item_ratio_b_over_a": paired_bootstrap_ci(tok_a, tok_b, "median_item_ratio", n_boot=args.n_boot),
        },
        "paired_tokens_mutually_solved": {
            "n_mutually_solved": len(mut_ids),
            "mean_diff_b_minus_a": paired_bootstrap_ci(mut_tok_a, mut_tok_b, "mean_diff", n_boot=args.n_boot),
            "ratio_b_over_a": paired_bootstrap_ci(mut_tok_a, mut_tok_b, "ratio", n_boot=args.n_boot),
            "geom_ratio_b_over_a": paired_bootstrap_ci(mut_tok_a, mut_tok_b, "geom_ratio", n_boot=args.n_boot),
            "median_item_ratio_b_over_a": paired_bootstrap_ci(mut_tok_a, mut_tok_b, "median_item_ratio", n_boot=args.n_boot),
        },
        "accuracy_at_equal_token_budget": at_budget,
    }

    # Include paired agentic metrics if present (with Agentic19 turns - valid_tool_calls fallback)
    if all("turns" in a_map[k] and "turns" in b_map[k] for k in common):
        def _err_of(d: dict[str, Any]) -> float:
            if "tool_errors" in d and d["tool_errors"] is not None:
                return float(d["tool_errors"])
            if "valid_tool_calls" in d and d["valid_tool_calls"] is not None:
                return float(max(0, int(d["turns"]) - int(d["valid_tool_calls"])))
            return 0.0

        ta = [float(a_map[k]["turns"]) for k in common]
        tb = [float(b_map[k]["turns"]) for k in common]
        ea = [_err_of(a_map[k]) for k in common]
        eb = [_err_of(b_map[k]) for k in common]
        report["paired_agentic"] = {
            "turns_diff_b_minus_a": paired_bootstrap_ci(ta, tb, "mean_diff", n_boot=args.n_boot),
            "tool_errors_diff_b_minus_a": paired_bootstrap_ci(ea, eb, "mean_diff", n_boot=args.n_boot),
        }

    txt = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
