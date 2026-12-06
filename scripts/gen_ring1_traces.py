#!/usr/bin/env python3
"""Async verified on-policy DeepSeek-V4.1-Flash-1017 trace generator against Ring One.

Generates 100% permissively-licensed (MIT / Apache-2.0) supervised + retention traces across
true `effort=high (75)`, `effort=low (50)`, and `Direct` modes, with:
  - Pre-generation 13-gram decontamination against LiveCodeBench v1-v6, HumanEval+, MBPP+
  - Isolated Python subprocess unit-test verification for LeetCodeDataset-train (Apache-2.0)
  - Exact normalized answer verification for OpenR1-Math-220k (Apache-2.0) and GSM8K-train (MIT)
  - On-policy stock Direct responses for UltraChat-200k (MIT) retention (KL anchor)
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import argparse
import asyncio
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import httpx
import pyarrow.parquet as pq

TRAINER_TOOLS = Path(str(_WS_ROOT / "mlx-stq-trainer/tools"))
sys.path.insert(0, str(TRAINER_TOOLS))
import loop_decontam  # noqa: E402


def build_decontam_index(decontam_dir: Path) -> loop_decontam.Index:
    items = []
    lcb_dir = decontam_dir / "lcb"
    for p in sorted(lcb_dir.glob("*.jsonl")):
        for line in p.read_text().split("\n"):
            if not line.strip():
                continue
            r = json.loads(line)
            items.append({
                "bench": "livecodebench",
                "id": str(r.get("question_id", "")),
                "repo": None,
                "text": f"{r.get('question_title', '')}\n{r.get('question_content', '')}\n{r.get('starter_code', '')}",
            })
    for p in sorted((decontam_dir / "humanevalplus").rglob("*.parquet")):
        for r in pq.read_table(p).to_pylist():
            items.append({
                "bench": "humaneval",
                "id": str(r.get("task_id", "")),
                "repo": None,
                "text": (r.get("prompt") or "") + (r.get("canonical_solution") or ""),
            })
    for p in sorted((decontam_dir / "mbppplus").rglob("*.parquet")):
        for r in pq.read_table(p).to_pylist():
            items.append({
                "bench": "mbpp",
                "id": str(r.get("task_id", "")),
                "repo": None,
                "text": f"{r.get('prompt', '')}\n{r.get('code', '')}\n" + "\n".join(r.get("test_list") or []),
            })
    print(f"[decontam] indexed {len(items)} benchmark items", flush=True)
    return loop_decontam.Index(items)


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def verify_leetcode(item: dict, content: str, timeout_s: float = 5.0) -> bool:
    code = extract_python_code(content)
    if not code or "def " not in code:
        return False
    prefix = item.get("prompt") or ""
    test_code = item.get("test") or ""
    entry_point = item.get("entry_point") or ""
    if not test_code or not entry_point:
        return False
    # Build standalone test script
    script = (
        f"{prefix}\n\n"
        f"{code}\n\n"
        f"{test_code}\n\n"
        f"check({entry_point})\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(script)
        tmp_path = tf.name
    try:
        res = subprocess.run(
            [sys.executable, "-I", tmp_path],
            capture_output=True,
            timeout=timeout_s,
            text=True,
        )
        return res.returncode == 0
    except Exception:
        return False
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def norm_math_str(s: str) -> str:
    s = str(s).strip()
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\:", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\dfrac", r"\\frac", s)
    s = re.sub(r"\\tfrac", r"\\frac", s)
    s = s.replace(",", "").replace(" ", "")
    return s.strip(".")


def parse_number(s: str) -> Fraction | None:
    s = norm_math_str(s)
    m = re.fullmatch(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m and int(m.group(2)) != 0:
        return Fraction(int(m.group(1)), int(m.group(2)))
    m2 = re.fullmatch(r"-\\frac\{(\d+)\}\{(\d+)\}", s)
    if m2 and int(m2.group(2)) != 0:
        return Fraction(-int(m2.group(1)), int(m2.group(2)))
    if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        try:
            return Fraction(s)
        except Exception:
            return None
    if re.fullmatch(r"-?\d+/-?\d+", s):
        try:
            return Fraction(s)
        except Exception:
            return None
    return None


def verify_math(gt: str, content: str) -> bool:
    pred = extract_boxed(content)
    if pred is None:
        # Fallback: last number on final line
        nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", content.strip().splitlines()[-1] if content.strip() else "")
        if not nums:
            return False
        pred = nums[-1]
    ng, np_ = norm_math_str(gt), norm_math_str(pred)
    if not ng or not np_:
        return False
    if ng == np_:
        return True
    fg, fp = parse_number(ng), parse_number(np_)
    if fg is not None and fp is not None:
        return fg == fp
    return False


def build_jobs(data_dir: Path, idx: loop_decontam.Index, args, rng: random.Random) -> list[dict]:
    jobs = []

    # 1. LeetCodeDataset-train (Apache-2.0)
    lc_rows = [json.loads(l) for l in (data_dir / "leetcode/LeetCodeDataset-train.jsonl").read_text().split("\n") if l.strip()]
    by_diff = defaultdict(list)
    for r in lc_rows:
        if r.get("test") and r.get("entry_point") and r.get("query"):
            by_diff[r.get("difficulty", "Medium")].append(r)
    for d in by_diff:
        rng.shuffle(by_diff[d])
    lc_pick = (
        by_diff["Medium"][: int(args.n_leetcode * 0.45)]
        + by_diff["Hard"][: int(args.n_leetcode * 0.30)]
        + by_diff["Easy"][: int(args.n_leetcode * 0.25)]
    )
    rng.shuffle(lc_pick)
    lc_added = 0
    for r in lc_pick:
        if lc_added >= args.n_leetcode:
            break
        prompt = r["query"]
        if len(prompt) > 4500 or idx.hits(prompt, None, 0.2):
            continue
        p = rng.random()
        if p < 0.45:
            mode, effort, max_tok, temp = "think", "high", 6144, 0.6
        elif p < 0.80:
            mode, effort, max_tok, temp = "think", "low", 3072, 0.6
        else:
            mode, effort, max_tok, temp = "direct", None, 2048, 0.4
        jobs.append({
            "id": f"lc_{r['task_id']}",
            "kind": "sup",
            "bucket": "leetcode",
            "difficulty": r.get("difficulty", "Medium"),
            "prompt": prompt,
            "mode": mode,
            "effort": effort,
            "max_tokens": max_tok,
            "temperature": temp,
            "meta": {"prompt": r.get("prompt", ""), "test": r["test"], "entry_point": r["entry_point"]},
        })
        lc_added += 1

    # 2. OpenR1-Math-220k (Apache-2.0)
    m_rows = pq.read_table(data_dir / "openr1_math/all/default-00000-of-00010.parquet").to_pylist()
    rng.shuffle(m_rows)
    m_added = 0
    for i, r in enumerate(m_rows):
        if m_added >= args.n_math:
            break
        prob = (r.get("problem") or "").strip()
        ans = (r.get("answer") or "").strip()
        sol = (r.get("solution") or "").strip()
        if not prob or not ans or len(prob) > 1200 or len(sol) > 2500 or len(ans) > 24:
            continue
        if parse_number(ans) is None and not re.fullmatch(r"[A-Za-z0-9\\{}\^\-_/\(\)\+\*\.]+", norm_math_str(ans)):
            continue
        if idx.hits(prob, None, 0.2):
            continue
        prompt = f"{prob}\n\nSolve the problem clearly and concisely, and put your final answer inside \\boxed{{}}."
        p = rng.random()
        if p < 0.45:
            mode, effort, max_tok, temp = "think", "high", 6144, 0.6
        elif p < 0.80:
            mode, effort, max_tok, temp = "think", "low", 3072, 0.6
        else:
            mode, effort, max_tok, temp = "direct", None, 1536, 0.3
        jobs.append({
            "id": f"openr1_{r.get('uuid', i)}",
            "kind": "sup",
            "bucket": "openr1_math",
            "difficulty": r.get("source", "math"),
            "prompt": prompt,
            "mode": mode,
            "effort": effort,
            "max_tokens": max_tok,
            "temperature": temp,
            "meta": {"answer": ans},
        })
        m_added += 1

    # 3. GSM8K-train (MIT)
    g_rows = pq.read_table(data_dir / "gsm8k/main/train-00000-of-00001.parquet").to_pylist()
    rng.shuffle(g_rows)
    g_added = 0
    for i, r in enumerate(g_rows):
        if g_added >= args.n_gsm8k:
            break
        q = (r.get("question") or "").strip()
        a_raw = (r.get("answer") or "").strip()
        if "####" not in a_raw or not q or idx.hits(q, None, 0.2):
            continue
        ans = a_raw.split("####")[-1].strip()
        prompt = f"{q}\n\nGive your final numeric answer inside \\boxed{{}}."
        p = rng.random()
        if p < 0.30:
            mode, effort, max_tok, temp = "think", "high", 3072, 0.6
        elif p < 0.70:
            mode, effort, max_tok, temp = "think", "low", 2048, 0.6
        else:
            mode, effort, max_tok, temp = "direct", None, 1024, 0.3
        jobs.append({
            "id": f"gsm8k_{i}",
            "kind": "sup",
            "bucket": "gsm8k",
            "difficulty": "gsm8k",
            "prompt": prompt,
            "mode": mode,
            "effort": effort,
            "max_tokens": max_tok,
            "temperature": temp,
            "meta": {"answer": ans},
        })
        g_added += 1

    # 4. UltraChat-200k (MIT) retention bucket (KL anchor, Direct)
    u_files = sorted((data_dir / "ultrachat").rglob("*.parquet"))
    u_rows = pq.read_table(u_files[0]).to_pylist()
    rng.shuffle(u_rows)
    u_added = 0
    for i, r in enumerate(u_rows):
        if u_added >= args.n_ret:
            break
        prompt = (r.get("prompt") or "").strip()
        if not prompt or len(prompt) < 20 or len(prompt) > 1000:
            continue
        if idx.hits(prompt, None, 0.2):
            continue
        jobs.append({
            "id": f"uc_{r.get('prompt_id', i)}",
            "kind": "ret",
            "bucket": "ultrachat_ret",
            "difficulty": "ret",
            "prompt": prompt,
            "mode": "direct",
            "effort": None,
            "max_tokens": 2048,
            "temperature": 0.6,
            "meta": {},
        })
        u_added += 1

    rng.shuffle(jobs)
    print(f"[jobs] built {len(jobs)} clean jobs (lc={lc_added}, math={m_added}, gsm8k={g_added}, ret={u_added})", flush=True)
    return jobs


EFFORT_NUM = {"low": 50, "high": 75, "max": 100}


async def run_all(args) -> None:
    data_dir = Path(args.datasets)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sup_path = out_dir / "ring1_sup_verified.jsonl"
    ret_path = out_dir / "ring1_ret.jsonl"
    seen_path = out_dir / "ring1_attempted_ids.txt"
    stats_path = out_dir / "ring1_gen_stats.json"

    done_ids: set[str] = set()
    if seen_path.exists():
        done_ids = {l.strip() for l in seen_path.read_text().splitlines() if l.strip()}

    idx = build_decontam_index(data_dir / "decontam")
    rng = random.Random(args.seed)
    jobs = [j for j in build_jobs(data_dir, idx, args, rng) if j["id"] not in done_ids]
    print(f"[run] remaining jobs={len(jobs)} (already attempted={len(done_ids)}) -> {args.base_url}", flush=True)
    if not jobs:
        return

    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    stats = defaultdict(int)
    t0 = time.perf_counter()

    limits = httpx.Limits(max_connections=args.concurrency + 4, max_keepalive_connections=args.concurrency + 4)
    async with httpx.AsyncClient(base_url=args.base_url, timeout=httpx.Timeout(240.0), limits=limits) as client:
        async def worker(job: dict) -> None:
            async with sem:
                body = {
                    "model": args.model,
                    "messages": [{"role": "user", "content": job["prompt"]}],
                    "max_tokens": job["max_tokens"],
                    "temperature": job["temperature"],
                    "top_p": 0.95,
                }
                if job["mode"] == "think":
                    body["chat_template_kwargs"] = {
                        "enable_thinking": True,
                        "reasoning_effort": job["effort"],
                    }
                else:
                    body["chat_template_kwargs"] = {"enable_thinking": False}
                try:
                    resp = await client.post("/v1/chat/completions", json=body)
                    resp.raise_for_status()
                    d = resp.json()
                except Exception as e:
                    async with lock:
                        stats["http_err"] += 1
                    print(f"[err] {job['id']}: {e}", flush=True)
                    return

                choice = d["choices"][0]
                finish = choice.get("finish_reason")
                msg = choice["message"]
                content = (msg.get("content") or "").strip()
                reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
                usage = d.get("usage") or {}
                comp_toks = int(usage.get("completion_tokens", 0))

                ok = False
                if finish == "stop" and content:
                    if job["bucket"] == "leetcode":
                        ok = await asyncio.to_thread(verify_leetcode, job["meta"], content)
                    elif job["bucket"] in ("openr1_math", "gsm8k"):
                        ok = verify_math(job["meta"]["answer"], content)
                    elif job["bucket"] == "ultrachat_ret":
                        ok = len(content) >= 40

                async with lock:
                    stats["attempted"] += 1
                    stats["completion_tokens"] += comp_toks
                    stats[f"{job['bucket']}_att"] += 1
                    with seen_path.open("a") as sf:
                        sf.write(job["id"] + "\n")
                    if ok:
                        stats["kept"] += 1
                        stats[f"{job['bucket']}_kept"] += 1
                        if job["kind"] == "ret":
                            rec = {
                                "id": job["id"],
                                "source": "ultrachat_mit_ring1",
                                "prompt": job["prompt"],
                                "answer": content,
                            }
                            with ret_path.open("a") as rf:
                                rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        else:
                            asst = {"role": "assistant", "content": content}
                            if job["mode"] == "think" and reasoning:
                                asst["reasoning_content"] = reasoning
                            rec = {
                                "id": job["id"],
                                "source": f"{job['bucket']}_ring1",
                                "difficulty": job["difficulty"],
                                "effort": EFFORT_NUM.get(job["effort"]) if (job["mode"] == "think" and reasoning) else None,
                                "messages": [
                                    {"role": "user", "content": job["prompt"]},
                                    asst,
                                ],
                            }
                            with sup_path.open("a") as sf2:
                                sf2.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    else:
                        stats["rejected"] += 1
                        if finish != "stop":
                            stats["truncated"] += 1

                    if stats["attempted"] % 20 == 0 or stats["attempted"] == len(jobs):
                        dt = time.perf_counter() - t0
                        tps = stats["completion_tokens"] / max(dt, 1e-6)
                        summary = dict(stats, elapsed_s=round(dt, 1), agg_tok_s=round(tps, 1))
                        stats_path.write_text(json.dumps(summary, indent=2) + "\n")
                        print(
                            f"[gen] {stats['attempted']}/{len(jobs)} kept={stats['kept']} "
                            f"(lc={stats['leetcode_kept']}/{stats['leetcode_att']} "
                            f"math={stats['openr1_math_kept']}/{stats['openr1_math_att']} "
                            f"gsm={stats['gsm8k_kept']}/{stats['gsm8k_att']} "
                            f"ret={stats['ultrachat_ret_kept']}/{stats['ultrachat_ret_att']}) "
                            f"trunc={stats['truncated']} {tps:.1f} tok/s",
                            flush=True,
                        )

        await asyncio.gather(*(worker(j) for j in jobs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=_os.environ.get("RING1_BASE_URL", "http://127.0.0.1:18091"))
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--datasets", default=str(_REPO_ROOT / "datasets"))
    ap.add_argument("--out", default=str(_REPO_ROOT / "ring1_traces"))
    ap.add_argument("--n-leetcode", type=int, default=550)
    ap.add_argument("--n-math", type=int, default=400)
    ap.add_argument("--n-gsm8k", type=int, default=200)
    ap.add_argument("--n-ret", type=int, default=350)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
