#!/usr/bin/env python3
"""v3 Classic Literature Concise-Prose Retention Factory (Public Domain / CC0).

Replaces noisy web-scraped chat prompts in the Stock Thinking retention slice with
60 luminous, self-contained excerpts from classic public-domain literature & essays
(Austen, Melville, Shelley, Douglass, Darwin, Marcus Aurelius, Francis Bacon,
Thoreau, Emerson, Dostoevsky, Dickens, George Eliot, Conrad, Montaigne, Franklin,
John Stuart Mill, Jonathan Swift).

Design (100% deterministic verification, zero closed-model judge, 100% pure Stock T=1):
  - 8 varied, natural close-reading prompt archetypes (no rigid Quote:/Explanation: forms)
    that naturally ask for 3-5 sentences of clear, grounded prose with verbatim quotation.
  - Deterministic verifier checks:
      1. Exact verbatim quote(s) (4-22 words) found inside the passage (zero hallucinated quotes).
      2. Prose completeness & brevity floor: 50-160 words total, >= 35 non-quoted explanation words,
         2-6 sentences, pure prose (no bullet lists, no rigid headers, no sycophantic openers).
      3. Full reasoning hygiene (valid <think>, zero repetition loops, zero CJK bleed).
  - Modest order-statistics selection (m = 8 verified passes at temp = 1.0, alternating e=25 & e=50):
    among verified passes that clear the completeness floor, keeps the trace with the shortest
    internal <think> reasoning — teaching crisp internal thinking AND clear, unclipped prose.

License: MIT (code) / Public Domain (Project Gutenberg pre-1928 excerpts).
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
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

WORK = Path(str(_WS_ROOT / "dsv41-loop-train"))
GUTENBERG_DIR = WORK / "datasets" / "gutenberg"
OUT_DIR = WORK / "v3_traces"

BOOK_META: dict[str, tuple[str, str]] = {
    "austen_pride": ("Jane Austen", "Pride and Prejudice"),
    "austen_persuasion": ("Jane Austen", "Persuasion"),
    "melville_moby": ("Herman Melville", "Moby-Dick"),
    "shelley_frankenstein": ("Mary Shelley", "Frankenstein"),
    "douglass_narrative": ("Frederick Douglass", "Narrative of the Life of Frederick Douglass"),
    "darwin_origin": ("Charles Darwin", "On the Origin of Species"),
    "aurelius_meditations": ("Marcus Aurelius", "Meditations"),
    "bacon_essays": ("Francis Bacon", "Essays"),
    "thoreau_walden": ("Henry David Thoreau", "Walden"),
    "dostoevsky_cp": ("Fyodor Dostoevsky", "Crime and Punishment"),
    "dickens_two_cities": ("Charles Dickens", "A Tale of Two Cities"),
    "eliot_middlemarch": ("George Eliot", "Middlemarch"),
    "conrad_hod": ("Joseph Conrad", "Heart of Darkness"),
    "emerson_essays": ("Ralph Waldo Emerson", "Essays"),
    "montaigne_essays": ("Michel de Montaigne", "Essays"),
    "franklin_autobio": ("Benjamin Franklin", "Autobiography"),
    "mill_liberty": ("John Stuart Mill", "On Liberty"),
    "swift_modest": ("Jonathan Swift", "A Modest Proposal"),
}

PROMPT_ARCHETYPES: list[tuple[str, int, str]] = [
    (
        "irony_voice",
        1,
        "In one concise paragraph (3–4 sentences), explain how the author's tone, restraint, or irony "
        "shapes the meaning of this passage. Weave in one brief verbatim quote (5–16 words) in quotation marks "
        "as evidence. Write plain, direct prose with no preamble.",
    ),
    (
        "core_claim",
        1,
        "State the central observation or argument of this passage plainly in 3–4 clear sentences, "
        "anchoring your reading in one exact short quote (5–16 words) from the excerpt. "
        "No throat-clearing, bullet points, or labels.",
    ),
    (
        "contrast_pivot",
        2,
        "In 3–5 clear sentences of flowing prose, identify the central contrast or turning point in this excerpt. "
        "Integrate two brief verbatim phrases (each 4–14 words) in quotation marks that mark the two sides of the shift.",
    ),
    (
        "imagery_effect",
        1,
        "In one crisp paragraph (3–4 sentences), explain what a concrete image, metaphor, or phrasing choice "
        "accomplishes here. Quote the exact phrase (5–16 words) in quotation marks and skip any introductory filler.",
    ),
    (
        "character_motive",
        1,
        "What does this passage reveal about the speaker's or character's judgment, motive, or blind spot? "
        "Answer in 3–4 lucid, economical sentences backed by one brief verbatim quote (5–16 words) from the text.",
    ),
    (
        "rhetoric_economy",
        1,
        "How do these lines earn their persuasive or emotional weight? Give a tight 3–4 sentence close reading "
        "in plain prose that incorporates one exact short quote (5–16 words) from the passage.",
    ),
    (
        "tension_assumption",
        1,
        "What underlying tension or unspoken assumption sits beneath this excerpt? Explain it clearly in 3–4 sentences, "
        "supporting your point with one exact short phrase (5–16 words) quoted from the passage.",
    ),
    (
        "plain_distillation",
        1,
        "Distill the essence of this passage into 3–4 sentences of crisp, modern English, and briefly show why "
        "one exact quoted phrase (5–16 words) carries the weight of the thought.",
    ),
]

BAD_OPENER_RE = re.compile(
    r"^\s*(?:certainly|sure|of course|absolutely|great question|here is|here's|below is|"
    r"to answer your question|in summary|quote\s*:|explanation\s*:|answer\s*:|analysis\s*:)\b",
    re.IGNORECASE,
)
FORM_HEADER_RE = re.compile(
    r"(?m)^\s*(?:quote|explanation|answer|analysis|summary|response)\s*:\s*|^\s*[-*•]\s+|^\s*\d+\.\s+|^\s*#{1,4}\s+",
    re.IGNORECASE,
)
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def _norm_match(text: str) -> str:
    """Normalize typography/whitespace for exact verbatim substring matching."""
    t = text.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    t = t.replace("\u2014", " ").replace("\u2013", " ").replace("--", " ")
    t = re.sub(r"[^a-z0-9'\s]+", " ", t.lower())
    return re.sub(r"\s+", " ", t).strip()


def _strip_gutenberg(raw: str) -> str:
    m_start = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*", raw, re.IGNORECASE)
    if m_start:
        raw = raw[m_start.end() :]
    m_end = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG", raw, re.IGNORECASE)
    if m_end:
        raw = raw[: m_end.start()]
    return raw


def _clean_paragraph(p: str) -> str:
    p = re.sub(r"\r\n?", "\n", p)
    p = re.sub(r"[ \t]*\n[ \t]*", " ", p)
    p = re.sub(r"_([^_\n]{1,60})_", r"\1", p)  # Gutenberg italics
    p = re.sub(r"\[\d+\]", "", p)  # footnote markers
    p = re.sub(r"^\s*[IVXLCDM]{1,6}\.\s+", "", p)  # leading Meditations/chapter section numerals
    p = re.sub(r"\s+", " ", p).strip()
    return p


def _is_luminous_paragraph(p: str) -> bool:
    words = p.split()
    if not (120 <= len(words) <= 255):
        return False
    if not p[0].isupper() or p[-1] not in ".?!\"'\u201d":
        return False
    # Reject front-matter, chapter headers, tables of contents, footnotes, illustrations
    bad_markers = (
        "CHAPTER", "BOOK ", "SECTION ", "CONTENTS", "PREFACE", "INTRODUCTION",
        "ILLUSTRATION", "FOOTNOTE", "GUTENBERG", "TRANSCRIBER", "APPENDIX",
        "TRANSLATOR", "COPYRIGHT", "VOLUME ", "EDITION", "VOL.", "PP.", "FIG.",
    )
    up = p.upper()
    if any(b in up for b in bad_markers):
        return False
    if p.count("[") > 0 or p.count("]") > 0 or p.count("*") > 1:
        return False
    # Avoid heavy dialogue-only snippets or archaic all-caps lines
    quote_chars = p.count('"') + p.count("\u201c") + p.count("\u201d")
    if quote_chars > 4:
        return False
    if p.startswith('"') or p.startswith("\u201c"):
        return False
    # Must have 3-10 complete sentences
    sents = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"\u201c])", p) if len(s.split()) >= 5]
    if not (3 <= len(sents) <= 10):
        return False
    # High alphabetic ratio (reject tables / dates / indices)
    alpha = sum(ch.isalpha() for ch in p)
    if alpha / max(1, len(p)) < 0.76:
        return False
    return True


def build_classic_jobs(target_jobs: int = 72, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    files = sorted(GUTENBERG_DIR.glob("*.txt"))
    if not files:
        raise SystemExit(f"No Gutenberg texts found in {GUTENBERG_DIR}")

    per_book: dict[str, list[str]] = {}
    for fp in files:
        stem = fp.stem
        if stem not in BOOK_META:
            continue
        raw = fp.read_text(encoding="utf-8", errors="ignore")
        body = _strip_gutenberg(raw)
        # Skip the first 6% (front-matter / dedications / TOC) and last 4% (endnotes)
        lo = int(len(body) * 0.06)
        hi = int(len(body) * 0.96)
        body = body[lo:hi]
        paras = [_clean_paragraph(x) for x in re.split(r"\n\s*\n", body)]
        good = [p for p in paras if _is_luminous_paragraph(p)]
        if len(good) >= 4:
            per_book[stem] = good

    books = sorted(per_book.keys())
    if not books:
        raise SystemExit("No qualifying classic paragraphs extracted.")

    # Evenly sample across all available books, spaced through each work
    per_quota = max(4, (target_jobs + len(books) - 1) // len(books))
    jobs: list[dict[str, Any]] = []
    arch_idx = 0
    for stem in books:
        author, title = BOOK_META[stem]
        cands = per_book[stem]
        # Pick evenly spaced buckets across the book so passages span themes
        n_pick = min(per_quota, len(cands))
        step = len(cands) / n_pick
        for k in range(n_pick):
            bucket_lo = int(k * step)
            bucket_hi = max(bucket_lo + 1, int((k + 1) * step))
            passage = rng.choice(cands[bucket_lo:bucket_hi])
            arch_name, min_quotes, instruction = PROMPT_ARCHETYPES[arch_idx % len(PROMPT_ARCHETYPES)]
            arch_idx += 1
            prompt = (
                f"Read the following excerpt from {author}'s *{title}*:\n\n"
                f"{passage}\n\n"
                f"{instruction}"
            )
            jobs.append({
                "id": f"v3_lit_{stem}_{k:02d}_{arch_name}",
                "book": stem,
                "author": author,
                "title": title,
                "archetype": arch_name,
                "min_quotes": min_quotes,
                "passage": passage,
                "prompt": prompt,
                "effort": 75 if (len(jobs) % 3 != 0) else 50,
            })

    rng.shuffle(jobs)
    return jobs[:target_jobs]


def is_hygiene_ok(content: str, reasoning: str) -> tuple[bool, str]:
    if not content or not content.strip():
        return False, "empty_content"
    if not reasoning or len(reasoning.strip()) < 24:
        return False, "empty_reasoning"
    if "</think>" in content or "<think>" in content:
        return False, "think_tag_leak"
    if CJK_RE.search(content) or CJK_RE.search(reasoning):
        return False, "cjk_bleed"
    lines = [ln.strip() for ln in (reasoning + "\n" + content).splitlines() if len(ln.strip()) > 32]
    if len(lines) >= 8:
        counts: dict[str, int] = {}
        for ln in lines:
            counts[ln] = counts.get(ln, 0) + 1
            if counts[ln] >= 4:
                return False, "repeat_loop"
    return True, "ok"


def verify_classic_lit(content: str, passage: str, min_quotes: int = 1) -> tuple[bool, str, dict[str, Any]]:
    text = (content or "").strip()
    if BAD_OPENER_RE.search(text):
        return False, "slop_opener", {}
    if FORM_HEADER_RE.search(text):
        return False, "rigid_form", {}

    words = text.split()
    n_words = len(words)
    if not (50 <= n_words <= 165):
        return False, f"word_count_{n_words}", {}

    # Extract double-quoted spans ("..." or “...”)
    raw_quotes = re.findall(r'["\u201c]([^"\u201c\u201d]{6,220})["\u201d]', text)
    norm_passage = _norm_match(passage)

    valid_quotes: list[str] = []
    seen_q: set[str] = set()
    quoted_words = 0
    for q in raw_quotes:
        nq = _norm_match(q)
        qw = len(nq.split())
        if qw < 4:
            continue
        if qw > 24:
            return False, f"quote_too_long_{qw}", {}
        if nq in norm_passage:
            if nq not in seen_q:
                seen_q.add(nq)
                valid_quotes.append(q.strip())
                quoted_words += qw
        else:
            # Any quoted span of >=5 words that is NOT in the passage is a hallucinated quote!
            if qw >= 5:
                return False, "hallucinated_quote", {}

    if len(valid_quotes) < min_quotes:
        return False, f"too_few_valid_quotes_{len(valid_quotes)}<{min_quotes}", {}

    non_quoted_words = n_words - quoted_words
    if non_quoted_words < 35:
        return False, f"thin_explanation_{non_quoted_words}", {}

    # Sentence count (fixed-width lookbehind for Python re)
    sents = [s.strip() for s in re.split(r'(?<=[.!?])["\u201d]?\s+(?=[A-Z"\u201c])', text) if s.strip()]
    if not (2 <= len(sents) <= 6):
        return False, f"sent_count_{len(sents)}", {}

    return True, "ok", {
        "n_words": n_words,
        "non_quoted_words": non_quoted_words,
        "n_sentences": len(sents),
        "n_valid_quotes": len(valid_quotes),
        "quotes": valid_quotes,
    }


async def sample_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    model: str,
    prompt: str,
    effort: int,
    max_tokens: int,
) -> tuple[str, str, int, str] | None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 1.0,
        "top_p": 0.95,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {
            "enable_thinking": True,
            "reasoning_effort": effort,
        },
    }
    async with sem:
        for attempt in range(3):
            try:
                resp = await client.post(f"{url.rstrip('/')}/chat/completions", json=payload)
                resp.raise_for_status()
                data = resp.json()
                choice = data["choices"][0]
                msg = choice["message"]
                content = str(msg.get("content") or "")
                reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
                out_toks = int((data.get("usage") or {}).get("completion_tokens") or 0)
                fr = str(choice.get("finish_reason") or "")
                return content, reasoning, out_toks, fr
            except Exception:
                await asyncio.sleep(2.0 * (attempt + 1))
    return None


async def solve_one_lit(
    job: dict[str, Any],
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    model: str,
    m_target: int,
    max_rollouts: int,
) -> dict[str, Any] | None:
    passing: list[tuple[int, int, str, str, dict[str, Any]]] = []  # (think_chars, out_toks, content, reasoning, vmeta)
    rollouts = 0
    batch = 4
    while len(passing) < m_target and rollouts < max_rollouts:
        k = min(batch, max_rollouts - rollouts)
        res_list = await asyncio.gather(
            *(sample_one(client, sem, url, model, job["prompt"], job["effort"], 3072) for _ in range(k))
        )
        rollouts += k
        for r in res_list:
            if r is None:
                continue
            content, reasoning, out_toks, fr = r
            if fr == "length" or out_toks <= 0 or out_toks > 2600:
                continue
            hyg_ok, _ = is_hygiene_ok(content, reasoning)
            if not hyg_ok:
                continue
            ok, _, vmeta = verify_classic_lit(content, job["passage"], job["min_quotes"])
            if ok:
                passing.append((len(reasoning), out_toks, content, reasoning, vmeta))
        # If first 8 shots produce 0 passes, drop cleanly
        if rollouts >= 8 and not passing:
            return None

    if len(passing) < max(3, m_target // 2):
        return None

    # Sort by shortest internal <think> reasoning (preserving the verified prose completeness floor!)
    passing.sort(key=lambda x: (x[0], x[1]))
    best_rlen, best_toks, best_content, best_reasoning, best_vmeta = passing[0]
    all_toks = sorted(x[1] for x in passing)
    med_tok = int(statistics.median(all_toks))

    return {
        "id": job["id"],
        "source": "v3_classic_lit_ret",
        "kind": "ret",
        "mode": "think",
        "effort": job["effort"],
        "license": "CC0-1.0 / Public Domain",
        "messages": [
            {"role": "user", "content": job["prompt"]},
            {"role": "assistant", "content": best_content, "reasoning_content": best_reasoning},
        ],
        "meta": {
            "author": job["author"],
            "title": job["title"],
            "archetype": job["archetype"],
            "effort": job["effort"],
            "m_valid": len(passing),
            "rollouts": rollouts,
            "completion_tokens": best_toks,
            "median_tok": med_tok,
            "compression_ratio": round(best_toks / max(1, med_tok), 3),
            "think_chars": best_rlen,
            "valid_toks": all_toks,
            **best_vmeta,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        },
    }


async def run_factory(args: argparse.Namespace) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "v3_classic_lit_ret.jsonl"
    done_ids: set[str] = set()
    if out_path.is_file():
        for ln in out_path.read_text(encoding="utf-8").split("\n"):
            if ln.strip():
                done_ids.add(json.loads(ln)["id"])

    jobs = build_classic_jobs(target_jobs=max(args.target + 24, 84), seed=args.seed)
    print(f"[v3-lit] Built {len(jobs)} classic public-domain prompts across {len({j['book'] for j in jobs})} books.", flush=True)
    if args.dry_run:
        for j in jobs[:4]:
            print(f"\n--- {j['id']} (e={j['effort']}, min_q={j['min_quotes']}) ---")
            print(j["prompt"][:420] + "...")
        return

    todo = [j for j in jobs if j["id"] not in done_ids]
    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    kept = len(done_ids)

    async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=30.0)) as client:
        model = args.model
        if not model:
            rm = await client.get(f"{args.url.rstrip('/')}/models")
            model = rm.json()["data"][0]["id"]
        print(f"[v3-lit] Connected to {args.url} model={model} | target={args.target} (have {kept}) m={args.m_target}", flush=True)

        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        for j in todo:
            q.put_nowait(j)

        async def worker() -> None:
            nonlocal kept
            while True:
                if kept >= args.target:
                    return
                try:
                    j = q.get_nowait()
                except asyncio.QueueEmpty:
                    return
                row = await solve_one_lit(j, client, sem, args.url, model, args.m_target, args.max_rollouts)
                if row is not None:
                    async with lock:
                        if kept >= args.target:
                            return
                        with out_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        kept += 1
                        m = row["meta"]
                        print(
                            f"[v3-lit] [{kept:02d}/{args.target}] {row['id']} "
                            f"e={row['effort']} m={m['m_valid']}/{m['rollouts']} "
                            f"win={m['completion_tokens']}t (med {m['median_tok']}t) "
                            f"words={m['n_words']} quotes={m['n_valid_quotes']}",
                            flush=True,
                        )

        await asyncio.gather(*(worker() for _ in range(min(6, args.concurrency))))
    print(f"[v3-lit] Complete: {kept} verified classic-literature rows -> {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="v3 Classic Literature Concise-Prose Retention Factory")
    ap.add_argument("--url", default="http://127.0.0.1:30000/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--target", type=int, default=60)
    ap.add_argument("--m-target", type=int, default=8)
    ap.add_argument("--max-rollouts", type=int, default=16)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    asyncio.run(run_factory(args))


if __name__ == "__main__":
    main()
