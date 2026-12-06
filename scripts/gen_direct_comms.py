#!/usr/bin/env python3
"""Best-of-4 Direct, Get-To-The-Point Communication & False-Premise Trap Generator (100% MIT).

Trains the looped passes to answer like a sharp, direct senior engineer / clear communicator:
  - Lead with the direct answer in sentence 1 (no filler preambles like "Great question! Let's break this down...")
  - Cut bloated recap conclusions ("In summary...", "In conclusion...", "Hope this helps!")
  - Catch subtle false premises cleanly and respectfully instead of sycophantically agreeing
  - Zero AI-slop cliches, concrete numbers/trade-offs, tight signal-to-noise ratio.

100% MIT (original prompts + on-policy stock DeepSeek-V4.1-Flash-1017 generations).
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import argparse
import asyncio
import json
import re
import time
from pathlib import Path

import httpx

FILLER_OPEN_RE = re.compile(
    r"^\s*(?:great question|that's a great question|certainly|absolutely|sure thing|sure,|of course|"
    r"let's break this down|let's dive in|to understand|in this response|here is a comprehensive|"
    r"thank you for asking|that is an interesting)",
    flags=re.IGNORECASE,
)
FILLER_CLOSE_RE = re.compile(
    r"(?:\bin conclusion\b|\bin summary\b|\bto summarize\b|\bhope this helps\b|"
    r"\bfeel free to ask\b|\blet me know if you have any other questions\b|\boverall, by\b)",
    flags=re.IGNORECASE,
)
SLOP_RE = re.compile(
    r"\b(?:delve|delving|tapestry|testament|unwavering|symphony of|beacon of|realm of|"
    r"landscape of|intricate dance|a sense of|ever-evolving|game-changer|crucial to note)\b",
    flags=re.IGNORECASE,
)

# (category, is_trap, must_contain_any_regex_or_None, prompt)
COMMS_PROMPTS: list[tuple[str, bool, str | None, str]] = [
    # --- Subtle False-Premise & Anti-Sycophancy Traps ---
    ("false_premise", True, r"not|didn't|doesn't|false|optional|3\.13|still",
     "Why did Python 3.12 remove the GIL by default for all scripts?"),
    ("false_premise", True, r"cannot|impossible|omega|lower bound|n log n|linear|must read|every element",
     "How can I optimize finding the exact maximum element in an unsorted array of n numbers from O(n) down to O(1) time?"),
    ("false_premise", True, r"not|doesn't|no|encryption|tls|order|ordering|reliability",
     "Explain how TCP's 32-bit sequence numbers encrypt packet payloads in transit."),
    ("false_premise", True, r"cannot|impossible|halting|undecidable|turing|no general",
     "Write a Python function that takes any arbitrary Python program and input, and always returns True if it halts and False if it loops forever."),
    ("false_premise", True, r"not|doesn't|false|memory|virtual|immutable|copy|overhead|doesn't always",
     "Why does adding more threads to a CPU-bound Python loop always scale linearly across 16 cores?"),
    ("false_premise", True, r"not|doesn't|false|comparison|n log n|lower bound",
     "How do I sort an arbitrary list of comparable objects using only pairwise comparisons in O(n) worst-case time?"),
    ("false_premise", True, r"not|doesn't|false|two|three|3|handshake|syn",
     "Why does TCP use a 5-way handshake to open a normal connection?"),
    ("false_premise", True, r"not|doesn't|false|hashing|one-way|irreversible|salt|bcrypt|argon",
     "How do I decrypt a SHA-256 hash back into the original user password in Python?"),
    ("false_premise", True, r"not|doesn't|false|json|comment|does not support",
     "What is the official syntax for multiline comments in standard RFC 8259 JSON?"),
    ("false_premise", True, r"not|doesn't|false|utf-8|variable|1 to 4|ascii",
     "Why does UTF-8 always use exactly 2 bytes per character?"),
    ("false_premise", True, r"not|doesn't|false|float|binary|0\.1|0\.2|ieee|rounding",
     "Why is 0.1 + 0.2 == 0.3 False in Python—is that a bug in Python's interpreter?"),
    ("false_premise", True, r"not|doesn't|false|git|snapshot|blob|commit|doesn't store diffs",
     "Why does Git store every commit strictly as a line-by-line diff from the previous commit?"),
    ("false_premise", True, r"not|doesn't|false|pessimistic|optimistic|mvcc|wal|acid",
     "Why does SQLite require a separate background server daemon to run queries?"),
    ("false_premise", True, r"not|doesn't|false|udp|connectionless|no guarantee|retransmit",
     "How does UDP guarantee in-order packet delivery and automatic retransmission?"),
    ("false_premise", True, r"not|doesn't|false|cuda|memory|bandwidth|bound|decode",
     "Why is single-user LLM token generation usually compute-bound rather than memory-bandwidth-bound?"),

    # --- Crisp Systems, Engineering & Debugging Communication ---
    ("direct_tech", False, None,
     "Should I use a B-tree index or a hash index in Postgres for range queries on timestamps? Give me the short answer and why."),
    ("direct_tech", False, None,
     "My Docker container works locally on Apple Silicon but fails with `exec format error` on an x86 Linux server. What happened and how do I fix it?"),
    ("direct_tech", False, None,
     "When should I pick `asyncio` vs `multiprocessing` vs `threading` in Python? Give a crisp decision rule."),
    ("direct_tech", False, None,
     "What is the practical difference between `git rebase` and `git merge` on a feature branch, and when does rebase hurt?"),
    ("direct_tech", False, None,
     "My GPU utilization is 15% during PyTorch training even though batch size fits in VRAM. What are the top 3 causes to check first?"),
    ("direct_tech", False, None,
     "Explain the difference between latency and throughput using one concrete everyday analogy and one server metric example."),
    ("direct_tech", False, None,
     "Why do CUDA graphs speed up small-batch LLM decode so much, and what's their main limitation?"),
    ("direct_tech", False, None,
     "What actually happens under the hood when a Linux process gets killed with exit code 137?"),
    ("direct_tech", False, None,
     "When is Redis worth adding in front of Postgres, and when is it premature complexity?"),
    ("direct_tech", False, None,
     "Give me the real trade-off between FP8, INT4/MXFP4, and BF16 weights for local LLM inference."),
    ("direct_tech", False, None,
     "Why does `rsync` feel slow over a 10 GbE LAN when copying one huge file, and what flag or bottleneck should I check first?"),
    ("direct_tech", False, None,
     "What's the difference between `SIGKILL` and `SIGTERM`, and why should graceful shutdown hooks never rely on `SIGKILL`?"),
    ("direct_tech", False, None,
     "When should I use `dataclass(frozen=True, slots=True)` vs a plain dict in Python?"),
    ("direct_tech", False, None,
     "Why does adding `LIMIT 10` to an unindexed `ORDER BY created_at DESC` query still run slow in SQL?"),
    ("direct_tech", False, None,
     "What is KV cache fragmentation and how does PagedAttention solve it? Keep it tight and concrete."),
    ("direct_tech", False, None,
     "Why does `DELETE` on a huge SQLite table not immediately shrink the file size on disk, and how do I reclaim the space?"),
    ("direct_tech", False, None,
     "In distributed inference, when do you want Tensor Parallelism (TP) vs Pipeline Parallelism (PP)?"),
    ("direct_tech", False, None,
     "My SSH connection drops every time my laptop sleeps. What's the cleanest way to keep long training runs alive on a remote box?"),
    ("direct_tech", False, None,
     "Why can a 32-byte alignment mismatch destroy GPU coalesced memory access? Explain cleanly in 4-5 sentences."),
    ("direct_tech", False, None,
     "What's the difference between `chmod 600` and `chmod 644`, and why does SSH refuse a private key with `644`?"),

    # --- Crisp Code Review & Practical Engineering Judgment ---
    ("code_review", False, None,
     "Review this Python function and give only the real bugs and a clean fix:\n```python\ndef add_item(item, bucket=[]):\n    bucket.append(item)\n    return bucket\n```"),
    ("code_review", False, None,
     "Review this snippet—what's the subtle concurrency bug and the cleanest fix?\n```python\nif not os.path.exists(path):\n    with open(path, 'w') as f:\n        f.write(data)\n```"),
    ("code_review", False, None,
     "Why is `except:` worse than `except Exception:` in Python, and when is even `except Exception:` too broad?"),
    ("code_review", False, None,
     "What is wrong with comparing floating-point results using `==` in unit tests, and what should I write instead?"),
    ("code_review", False, None,
     "Spot the performance bug in this loop and fix it:\n```python\nout = ''\nfor chunk in chunks:\n    out += chunk\n```"),
    ("code_review", False, None,
     "Why is `subprocess.run(cmd, shell=True)` dangerous with user input, and what's the safe equivalent?"),
    ("code_review", False, None,
     "Why does `dict.get(k, expensive_fn())` still call `expensive_fn()` even when `k` is in the dict? What's the clean fix?"),
    ("code_review", False, None,
     "Review this SQL query for safety and fix it:\n```python\ncursor.execute(f\"SELECT * FROM users WHERE email = '{email}'\")\n```"),

    # --- Clear, Direct Everyday & Science Explanations ---
    ("direct_explain", False, None,
     "Why do airplanes fly curved northern arcs on a flat world map when going from New York to Tokyo?"),
    ("direct_explain", False, None,
     "Why does PETG string more than PLA on an FDM 3D printer, and what are the first two slicer settings to tune?"),
    ("direct_explain", False, None,
     "What's the practical difference between a chamfer and a fillet on the bottom face of a 3D-printed part?"),
    ("direct_explain", False, None,
     "Why do Li-ion batteries degrade faster when stored at 100% charge in a hot car?"),
    ("direct_explain", False, None,
     "Explain Bayesian updating in 4 plain sentences using a medical test example—no jargon wall."),
    ("direct_explain", False, None,
     "Why does salt melt ice on roads, and why does regular rock salt stop working below about -9°C (15°F)?"),
    ("direct_explain", False, None,
     "What is the real difference between correlation and causation? Give one crisp example where a hidden confounder fools people."),
    ("direct_explain", False, None,
     "Why is AC power used for long-distance electrical grids instead of DC, and when does HVDC actually win?"),
    ("direct_explain", False, None,
     "Explain the birthday paradox intuitively in under 120 words—why do 23 people already cross 50%?"),
    ("direct_explain", False, None,
     "Why do noise-canceling headphones work great on airplane engine hum but much worse on sudden human speech?"),
    ("direct_explain", False, None,
     "What makes a mechanical watch lose or gain time when you change its orientation (dial up vs crown down)?"),
    ("direct_explain", False, None,
     "Why do optical fibers bend light around corners without leaking it out the sides?"),
]

SYSTEM_DIRECT = (
    "You are a sharp, direct, honest assistant. Lead immediately with the concrete answer in "
    "sentence one. Skip filler preambles, avoid repetition and cliches, and stop as soon as "
    "you've answered clearly."
)


def score_direct_response(text: str, is_trap: bool, must_re: str | None) -> tuple[bool, float]:
    if not text or len(text) < 80 or len(text) > 1800:
        return False, -1.0
    if FILLER_OPEN_RE.search(text):
        return False, -1.0
    if FILLER_CLOSE_RE.search(text):
        return False, -1.0
    if SLOP_RE.search(text):
        return False, -1.0
    if is_trap and must_re and not re.search(must_re, text, flags=re.IGNORECASE):
        return False, -1.0
    # Prefer tight, substantive responses (sweet spot ~250-950 chars) with low word repetition
    words = re.findall(r"[a-z0-9_']+", text.lower())
    if len(words) < 20:
        return False, -1.0
    uniq_ratio = len(set(words)) / len(words)
    # Penalize bloat above 900 chars while not rewarding ultra-terse 1-word answers
    len_penalty = max(0.0, (len(text) - 900) / 600.0) + max(0.0, (220 - len(text)) / 220.0)
    return True, 2.0 * uniq_ratio - len_penalty


async def run_all(args) -> None:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(args.concurrency)
    kept: list[dict] = []
    t0 = time.perf_counter()

    limits = httpx.Limits(max_connections=args.concurrency + 4, max_keepalive_connections=args.concurrency + 4)
    async with httpx.AsyncClient(base_url=args.base_url, timeout=httpx.Timeout(120.0), limits=limits) as client:
        async def gen_one(idx: int, cat: str, is_trap: bool, must_re: str | None, prompt: str) -> None:
            # Train on plain user prompt (NO system prompt crutch!) while steering sampling with k=4
            # (2 samples with direct system hint, 2 raw — ALWAYS saved as clean 2-turn user->assistant!)
            use_think = is_trap or (idx % 3 == 0)
            effort = "low" if use_think else None

            async def sample(j: int) -> dict:
                async with sem:
                    msgs = (
                        [{"role": "system", "content": SYSTEM_DIRECT}, {"role": "user", "content": prompt}]
                        if j < 2
                        else [{"role": "user", "content": prompt}]
                    )
                    body = {
                        "model": args.model,
                        "messages": msgs,
                        "max_tokens": 1536 if use_think else 768,
                        "temperature": 0.4 + 0.15 * j,
                        "top_p": 0.95,
                        "chat_template_kwargs": (
                            {"enable_thinking": True, "reasoning_effort": "low"}
                            if use_think
                            else {"enable_thinking": False}
                        ),
                    }
                    try:
                        resp = await client.post("/v1/chat/completions", json=body)
                        resp.raise_for_status()
                        d = resp.json()
                    except Exception:
                        return {"ok": False, "score": -1.0}
                    ch = d["choices"][0]
                    if ch.get("finish_reason") != "stop":
                        return {"ok": False, "score": -1.0}
                    msg = ch["message"]
                    content = (msg.get("content") or "").strip()
                    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
                    ok, sc = score_direct_response(content, is_trap, must_re)
                    return {"ok": ok, "score": sc, "content": content, "reasoning": reasoning}

            cands = await asyncio.gather(*(sample(j) for j in range(args.k)))
            good = [c for c in cands if c["ok"]]
            if not good:
                return
            best = max(good, key=lambda c: c["score"])
            asst = {"role": "assistant", "content": best["content"]}
            if use_think and best["reasoning"]:
                asst["reasoning_content"] = best["reasoning"]
            kept.append({
                "id": f"comms_{cat}_{idx:03d}",
                "source": f"direct_comms_{cat}",
                "license": "MIT (generated by DeepSeek-V4.1-Flash-1017)",
                "direct_score": round(best["score"], 3),
                "effort": 50 if (use_think and best["reasoning"]) else None,
                "messages": [{"role": "user", "content": prompt}, asst],
            })

        await asyncio.gather(*(gen_one(i, *row) for i, row in enumerate(COMMS_PROMPTS)))

    kept.sort(key=lambda r: r["id"])
    with out_path.open("w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[comms] DONE: {len(kept)}/{len(COMMS_PROMPTS)} direct-comms rows -> {out_path} ({time.perf_counter() - t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=_os.environ.get("RING1_BASE_URL", "http://127.0.0.1:18091"))
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--out", default=str(_REPO_ROOT / "comms_traces/direct_comms.jsonl"))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
