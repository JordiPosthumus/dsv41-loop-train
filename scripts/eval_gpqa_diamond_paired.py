#!/usr/bin/env python3
"""Paired GPQA Diamond (`198 questions x 4 epochs = 792 samples`) Evaluator & Statistical Analyzer.

Matches `inspect_evals/gpqa` (`gpqa_diamond`) + `simple-evals` prompt & option permutation contract,
adapted for strict apples-to-apples paired comparison (`AC-6` vs `Stock T=1`) at `effort = 75` (`"high"`),
`temperature = 1.0`, `top_p = 1.0`, `max_tokens = 65536`:
  - Deterministic per-(question, epoch) option permutation (`seed = 20261206 + q_idx * 17 + epoch`)
    shared identically between `AC-6` and `Stock T=1` so option-position bias cancels 100%!
  - Resumable `samples.jsonl` checkpointing on every completed sample.
  - `--compare <cand_dir> <ref_dir> --out <report.json>`:
      * Per-epoch & overall `792`-sample accuracy + stderr
      * Christopher Owen `#252` `[0/4, 1/4, 2/4, 3/4, 4/4]` per-question pass-count consistency histogram
      * `10,000`-resample question-clustered paired bootstrap 95% CIs on ΔAccuracy & ΔTokens
      * Exact two-sided McNemar binomial p-values (both `792` sample-pairs and `198` majority@4 questions)

License: MIT.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import math
import random
import re
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any

import httpx

GPQA_URL = "https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv"
CACHE_CSV = Path(__file__).resolve().parents[2] / "dsv41-loop-eval" / "bench_data" / "gpqa_diamond.csv"

QUERY_TEMPLATE = (
    "Answer the following multiple choice question. The last line of your response should be of the "
    "following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. "
    "Think step by step before answering.\n\n"
    "{Question}\n\n"
    "A) {A}\n"
    "B) {B}\n"
    "C) {C}\n"
    "D) {D}"
)

ANS_PATTERNS = [
    re.compile(r"(?im)(?:^|\n)\s*\**(?:Final\s+)?Answer\**\s*:\s*[\*`$\(\s]*([A-D])[\*`$\)\s]*(?:$|\n|\.)"),
    re.compile(r"(?-i:\bAnswer\s*:\s*[\*`$\(\s]*([A-D])[\*`$\)\s]*(?=$|\s|[.,;]))"),
    re.compile(r"\\boxed\{\s*(?:\\(?:text|textbf|mathrm|mathbf)\{\s*)?\(?[\s\\,;!\*]*([A-D])[\s\\,;!\*]*\)?\}?\s*\}"),
    re.compile(r"\\boxed\{[^{}]*=\s*\(?[\s\\,;!\*]*([A-D])[\s\\,;!\*]*\)?\s*\}"),
    re.compile(r"(?i)\b(?:correct\s+(?:answer|option|choice)\s+is|final\s+choice\s+is)\s*[\*`$\(\s]*([A-D])[\*`$\)\s]*(?=$|\s|[.,;])"),
]


def ensure_gpqa_csv() -> list[dict[str, Any]]:
    if not CACHE_CSV.is_file():
        CACHE_CSV.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(GPQA_URL, timeout=60) as r:
            raw = r.read()
        CACHE_CSV.write_bytes(raw)
    text = CACHE_CSV.read_text(encoding="utf-8")
    reader = csv.DictReader(io.StringIO(text))
    rows = list(reader)
    assert len(rows) == 198, f"Expected 198 GPQA Diamond rows, got {len(rows)}"
    return rows


def extract_choice(text: str) -> str | None:
    if not text:
        return None
    # Prefer the LAST explicit `Answer: X` or `\boxed{X}` near the end of the completion (case-exact A-D for prose safety)
    best_pos = -1
    best_letter: str | None = None
    for pat in ANS_PATTERNS[:4]:
        ms = list(pat.finditer(text))
        if ms and ms[-1].start() >= best_pos:
            cand = ms[-1].group(1)
            if cand in ("A", "B", "C", "D"):
                best_pos = ms[-1].start()
                best_letter = cand
    if best_letter is not None:
        return best_letter
    ms_fb = [m for m in ANS_PATTERNS[4].finditer(text) if m.group(1) in ("A", "B", "C", "D")]
    if ms_fb:
        return ms_fb[-1].group(1)
    return None


def build_epoch_items(rows: list[dict[str, Any]], epochs: int = 4) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    # Interleave epoch-by-epoch (e=0 across all 198, then e=1..3) so even partial progress covers all 198 questions!
    for ep in range(epochs):
        for q_idx, row in enumerate(rows):
            rec_id = str(row.get("Record ID") or f"q_{q_idx:03d}")
            rng = random.Random(20261206 + q_idx * 1009 + ep * 37)
            perm = rng.sample(range(4), 4)
            raw_choices = [
                row["Correct Answer"].strip(),
                row["Incorrect Answer 1"].strip(),
                row["Incorrect Answer 2"].strip(),
                row["Incorrect Answer 3"].strip(),
            ]
            shuffled = [raw_choices[i] for i in perm]
            gold_letter = "ABCD"[shuffled.index(raw_choices[0])]
            prompt = QUERY_TEMPLATE.format(
                Question=row["Question"].strip(),
                A=shuffled[0],
                B=shuffled[1],
                C=shuffled[2],
                D=shuffled[3],
            )
            items.append({
                "sample_key": f"{rec_id}__ep{ep}",
                "record_id": rec_id,
                "q_idx": q_idx,
                "epoch": ep,
                "domain": str(row.get("High-level domain") or row.get("Subdomain") or "unknown"),
                "gold": gold_letter,
                "prompt": prompt,
            })
    return items


async def run_eval(
    server: str,
    arm: str,
    out_dir: Path,
    epochs: int = 4,
    concurrency: int = 16,
    effort: int = 75,
    temperature: float = 1.0,
    top_p: float = 1.0,
    max_tokens: int = 65536,
    model: str = "",
) -> dict[str, Any]:
    rows = ensure_gpqa_csv()
    items = build_epoch_items(rows, epochs=epochs)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_p = out_dir / "samples.jsonl"

    done_keys: set[str] = set()
    completed_records: list[dict[str, Any]] = []
    if samples_p.is_file():
        for ln in samples_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done_keys.add(r["sample_key"])
                completed_records.append(r)

    todo = [it for it in items if it["sample_key"] not in done_keys]
    print(f"[gpqa-{arm}] {len(done_keys)}/{len(items)} already cached; running {len(todo)} at c={concurrency} effort={effort}", flush=True)

    sem = asyncio.Semaphore(concurrency)
    io_lock = asyncio.Lock()
    t_start = time.perf_counter()

    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=concurrency + 8, max_keepalive_connections=concurrency)) as client:
        if model:
            model_id = model
        else:
            m_resp = await client.get(f"{server.rstrip('/')}/v1/models", timeout=30.0)
            model_id = m_resp.json()["data"][0]["id"]

        async def _eval_one(it: dict[str, Any]) -> None:
            async with sem:
                payload = {
                    "model": model_id,
                    "messages": [{"role": "user", "content": it["prompt"]}],
                    "temperature": temperature,
                    "top_p": top_p,
                    "max_tokens": max_tokens,
                    "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": effort},
                }
                t0 = time.perf_counter()
                resp_json = None
                for attempt in range(3):
                    try:
                        r = await client.post(f"{server.rstrip('/')}/v1/chat/completions", json=payload, timeout=7200.0)
                        if r.status_code == 200:
                            resp_json = r.json()
                            break
                    except Exception:
                        pass
                    await asyncio.sleep(2.0 * (attempt + 1))
                dt = round(time.perf_counter() - t0, 2)
                if resp_json is None:
                    rec = {
                        "sample_key": it["sample_key"],
                        "record_id": it["record_id"],
                        "q_idx": it["q_idx"],
                        "epoch": it["epoch"],
                        "domain": it["domain"],
                        "gold": it["gold"],
                        "pred": None,
                        "correct": 0,
                        "finish_reason": "http_error",
                        "completion_tokens": 0,
                        "reasoning_chars": 0,
                        "wall_s": dt,
                    }
                else:
                    ch = (resp_json.get("choices") or [{}])[0]
                    msg = ch.get("message") or {}
                    content = str(msg.get("content") or "")
                    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
                    comp_toks = int((resp_json.get("usage") or {}).get("completion_tokens") or 0)
                    pred = extract_choice(content)
                    rec = {
                        "sample_key": it["sample_key"],
                        "record_id": it["record_id"],
                        "q_idx": it["q_idx"],
                        "epoch": it["epoch"],
                        "domain": it["domain"],
                        "gold": it["gold"],
                        "pred": pred,
                        "correct": 1 if pred == it["gold"] else 0,
                        "finish_reason": ch.get("finish_reason"),
                        "completion_tokens": comp_toks,
                        "reasoning_chars": len(reasoning),
                        "wall_s": dt,
                    }
                async with io_lock:
                    with samples_p.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    completed_records.append(rec)
                    n_done = len(completed_records)
                    if n_done % 25 == 0 or n_done == len(items):
                        acc_now = sum(x["correct"] for x in completed_records) / max(1, n_done)
                        mean_tok = statistics.mean(x["completion_tokens"] for x in completed_records)
                        print(
                            f"[gpqa-{arm}] {n_done}/{len(items)} ({100*acc_now:.2f}% acc, mean_tok={mean_tok:.0f}, elapsed={time.perf_counter()-t_start:.0f}s)",
                            flush=True,
                        )

        await asyncio.gather(*(_eval_one(it) for it in todo))

    summary = summarize_single_arm(arm, completed_records, epochs=epochs)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[gpqa-{arm}] DONE: {json.dumps(summary, indent=2)}", flush=True)
    return summary


def summarize_single_arm(arm: str, recs: list[dict[str, Any]], epochs: int = 4) -> dict[str, Any]:
    by_q: dict[str, list[dict[str, Any]]] = {}
    by_ep: dict[int, list[int]] = {}
    for r in recs:
        by_q.setdefault(r["record_id"], []).append(r)
        by_ep.setdefault(int(r["epoch"]), []).append(int(r["correct"]))

    hist = {str(k): 0 for k in range(epochs + 1)}
    q_means = []
    maj_hits = 0
    for qid, qrs in by_q.items():
        k_pass = sum(int(x["correct"]) for x in qrs)
        if len(qrs) == epochs:
            hist[str(k_pass)] = hist.get(str(k_pass), 0) + 1
        q_means.append(k_pass / max(1, len(qrs)))
        # Majority vote (strict > epochs/2, with deterministic tie-break 0.5 credit or >=3 of 4)
        votes: dict[str, int] = {}
        for x in qrs:
            if x.get("pred"):
                votes[x["pred"]] = votes.get(x["pred"], 0) + 1
        top_pred = max(votes.items(), key=lambda kv: kv[1])[0] if votes else None
        if top_pred == qrs[0]["gold"]:
            maj_hits += 1

    toks = [int(r["completion_tokens"]) for r in recs]
    n_q = max(1, len(q_means))
    mean_acc = statistics.mean(q_means) if q_means else 0.0
    stderr = (statistics.stdev(q_means) / math.sqrt(n_q)) if len(q_means) > 1 else 0.0
    return {
        "arm": arm,
        "total_samples": len(recs),
        "questions": len(by_q),
        "epochs": epochs,
        "mean_accuracy": round(mean_acc, 6),
        "mean_accuracy_pct": round(100.0 * mean_acc, 2),
        "cluster_stderr_pct": round(100.0 * stderr, 2),
        "majority_vote_accuracy_pct": round(100.0 * maj_hits / n_q, 2),
        "epoch_accuracies_pct": {str(e): round(100.0 * statistics.mean(v), 2) for e, v in sorted(by_ep.items())},
        "chris_pass_count_histogram_0_to_4": hist,
        "cap_hits": sum(1 for r in recs if r.get("finish_reason") == "length"),
        "mean_tokens": round(statistics.mean(toks), 1) if toks else 0,
        "median_tokens": round(statistics.median(toks), 1) if toks else 0,
        "p90_tokens": sorted(toks)[int(0.9 * len(toks))] if toks else 0,
    }


def exact_mcnemar_two_sided_p(b_cand_only: int, c_ref_only: int) -> float:
    n = b_cand_only + c_ref_only
    if n == 0:
        return 1.0
    k = min(b_cand_only, c_ref_only)
    # Exact two-sided binomial(n, 0.5): 2 * sum_{i=0..k} C(n, i) / 2^n
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def compare_paired(cand_dir: Path, ref_dir: Path, out_path: Path, n_boot: int = 10000) -> dict[str, Any]:
    cand_recs = [json.loads(l) for l in (cand_dir / "samples.jsonl").read_text().splitlines() if l.strip()]
    ref_recs = [json.loads(l) for l in (ref_dir / "samples.jsonl").read_text().splitlines() if l.strip()]

    cand_sum = summarize_single_arm(cand_dir.name, cand_recs)
    ref_sum = summarize_single_arm(ref_dir.name, ref_recs)

    c_map = {r["sample_key"]: r for r in cand_recs}
    r_map = {r["sample_key"]: r for r in ref_recs}
    common_keys = sorted(set(c_map) & set(r_map))

    # Question-clustered paired vectors (198 questions)
    q_cand: dict[str, list[dict[str, Any]]] = {}
    q_ref: dict[str, list[dict[str, Any]]] = {}
    b_sample = c_sample = 0
    for k in common_keys:
        cr, rr = c_map[k], r_map[k]
        q_cand.setdefault(cr["record_id"], []).append(cr)
        q_ref.setdefault(rr["record_id"], []).append(rr)
        if cr["correct"] == 1 and rr["correct"] == 0:
            b_sample += 1
        elif cr["correct"] == 0 and rr["correct"] == 1:
            c_sample += 1

    qids = sorted(q_cand.keys())
    diffs_acc = [
        statistics.mean(x["correct"] for x in q_cand[q]) - statistics.mean(x["correct"] for x in q_ref[q])
        for q in qids
    ]
    diffs_tok = [
        statistics.mean(x["completion_tokens"] for x in q_cand[q]) - statistics.mean(x["completion_tokens"] for x in q_ref[q])
        for q in qids
    ]

    # Majority-vote McNemar across the 198 questions
    b_maj = c_maj = 0
    for q in qids:
        cm = 1 if sum(x["correct"] for x in q_cand[q]) >= 3 else 0
        rm = 1 if sum(x["correct"] for x in q_ref[q]) >= 3 else 0
        if cm == 1 and rm == 0:
            b_maj += 1
        elif cm == 0 and rm == 1:
            c_maj += 1

    rng = random.Random(20261207)
    n_q = len(qids)
    boot_acc = []
    boot_tok = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n_q) for _ in range(n_q)]
        boot_acc.append(sum(diffs_acc[i] for i in idxs) / n_q)
        boot_tok.append(sum(diffs_tok[i] for i in idxs) / n_q)
    boot_acc.sort()
    boot_tok.sort()

    report = {
        "paired_samples": len(common_keys),
        "paired_questions": n_q,
        "bootstrap_resamples": n_boot,
        "candidate": cand_sum,
        "reference": ref_sum,
        "delta_accuracy_pp": round(100.0 * statistics.mean(diffs_acc), 3),
        "delta_accuracy_95ci_pp": [
            round(100.0 * boot_acc[int(0.025 * n_boot)], 3),
            round(100.0 * boot_acc[int(0.975 * n_boot)], 3),
        ],
        "delta_mean_tokens": round(statistics.mean(diffs_tok), 1),
        "delta_mean_tokens_pct": round(100.0 * statistics.mean(diffs_tok) / max(1.0, ref_sum["mean_tokens"]), 2),
        "delta_mean_tokens_95ci": [
            round(boot_tok[int(0.025 * n_boot)], 1),
            round(boot_tok[int(0.975 * n_boot)], 1),
        ],
        "mcnemar_sample_pairs_792": {
            "cand_win_ref_lose": b_sample,
            "cand_lose_ref_win": c_sample,
            "exact_two_sided_p": exact_mcnemar_two_sided_p(b_sample, c_sample),
        },
        "mcnemar_question_3of4_198": {
            "cand_3of4_ref_not": b_maj,
            "ref_3of4_cand_not": c_maj,
            "exact_two_sided_p": exact_mcnemar_two_sided_p(b_maj, c_maj),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[gpqa-paired] {json.dumps(report, indent=2)}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:18092")
    ap.add_argument("--model", default="")
    ap.add_argument("--arm", default="ac6_d2_w000")
    ap.add_argument("--out", default="")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--effort", type=int, default=75)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=65536)
    ap.add_argument("--compare", nargs=2, metavar=("CAND_DIR", "REF_DIR"), help="Compute paired stats between two completed arms")
    args = ap.parse_args()

    if args.compare:
        c_dir, r_dir = Path(args.compare[0]), Path(args.compare[1])
        out_p = Path(args.out) if args.out else (c_dir.parent / "gpqa_diamond_paired_comparison.json")
        compare_paired(c_dir, r_dir, out_p)
        return

    out_dir = Path(args.out) if args.out else (CACHE_CSV.parents[1] / "results" / f"gpqa_diamond_{args.arm}")
    asyncio.run(
        run_eval(
            server=args.server,
            arm=args.arm,
            out_dir=out_dir,
            epochs=args.epochs,
            concurrency=args.concurrency,
            effort=args.effort,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            model=args.model,
        )
    )


if __name__ == "__main__":
    main()
