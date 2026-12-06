#!/usr/bin/env python3
"""Curated Public-Domain Literary Craft + Best-of-4 Anti-Slop Creative Writing Generator.

100% Public Domain (Project Gutenberg pre-1928 classics) + MIT (stock DeepSeek-V4.1-Flash-1017):
  1. Public-Domain Literary Style Pairs (~35 rows):
     Downloads authentic public-domain chapters from Project Gutenberg (Jules Verne, Mary Shelley,
     Robert Louis Stevenson, Arthur Conan Doyle, Herman Melville) and pairs crisp style-conditioned
     user prompts with cleaned ~350-550 word passages (full provenance + Public Domain attribution).
  2. Best-of-4 Anti-Slop Modern Literary Craft (~70 rows):
     Samples k=4 completions from stock DeepSeek-V4.1-Flash-1017 across diverse creative writing,
     vivid scene-setting, dialogue subtext, essay clarity, and adventure-prose prompts; rejects
     any candidate containing common AI-slop cliches or repetition spirals; scores survivors by
     lexical richness and sentence-length burstiness to pick the sharpest, most human-sounding prose.
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import argparse
import asyncio
import json
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import httpx

SLOP_PATTERNS = [
    r"\bdelve\b", r"\bdelving\b", r"\btapestry\b", r"\btestament\b", r"\bunwavering\b",
    r"\bsymphony of\b", r"\bbeacon of\b", r"\brealm of\b", r"\blandscape of\b",
    r"\bintricate dance\b", r"\bshivers down\b", r"\bcouldn't help but\b", r"\bcould not help but\b",
    r"\bweight of the world\b", r"\ba sense of\b", r"\bin the heart of\b", r"\bechoed through the\b",
    r"\bdanced across\b", r"\bpainted the sky\b", r"\bwhispered secrets\b", r"\bkaleidoscope\b",
    r"\bpalpable\b", r"\bmelancholy\b", r"\bephemeral\b", r"\bethereal\b", r"\blabyrinthine\b",
]
SLOP_RE = re.compile("|".join(SLOP_PATTERNS), flags=re.IGNORECASE)

# Project Gutenberg Public Domain texts (all published pre-1923, verified US/worldwide Public Domain)
GUTENBERG_WORKS = [
    {
        "id": 164,
        "author": "Jules Verne",
        "title": "Twenty Thousand Leagues Under the Seas",
        "style": "the crisp, scientifically vivid 19th-century adventure prose of Jules Verne",
        "url": "https://www.gutenberg.org/cache/epub/164/pg164.txt",
    },
    {
        "id": 18857,
        "author": "Jules Verne",
        "title": "A Journey to the Centre of the Earth",
        "style": "the taut, wonder-filled expedition narrative style of Jules Verne",
        "url": "https://www.gutenberg.org/cache/epub/18857/pg18857.txt",
    },
    {
        "id": 103,
        "author": "Jules Verne",
        "title": "Around the World in Eighty Days",
        "style": "the brisk, witty, clockwork adventure prose of Jules Verne",
        "url": "https://www.gutenberg.org/cache/epub/103/pg103.txt",
    },
    {
        "id": 120,
        "author": "Robert Louis Stevenson",
        "title": "Treasure Island",
        "style": "the taut, atmospheric maritime adventure prose of Robert Louis Stevenson",
        "url": "https://www.gutenberg.org/cache/epub/120/pg120.txt",
    },
    {
        "id": 1661,
        "author": "Arthur Conan Doyle",
        "title": "The Adventures of Sherlock Holmes",
        "style": "the observant, razor-sharp detective prose of Arthur Conan Doyle",
        "url": "https://www.gutenberg.org/cache/epub/1661/pg1661.txt",
    },
    {
        "id": 84,
        "author": "Mary Shelley",
        "title": "Frankenstein",
        "style": "the evocative, gothic literary prose of Mary Shelley",
        "url": "https://www.gutenberg.org/cache/epub/84/pg84.txt",
    },
    {
        "id": 2701,
        "author": "Herman Melville",
        "title": "Moby-Dick",
        "style": "the muscular, rhythmic maritime literary prose of Herman Melville",
        "url": "https://www.gutenberg.org/cache/epub/2701/pg2701.txt",
    },
]

CRAFT_PROMPTS = [
    ("adventure_verne", "Write a 350-word scene in the crisp, scientifically grounded adventure prose of Jules Verne: a brass-hulled bathysphere descends past 4,000 meters into a volcanic trench where hydrothermal vents illuminate an uncharted cavern. Use precise physical detail and active verbs; avoid cliches."),
    ("adventure_verne", "Write a 350-word narrative passage inspired by Jules Verne: two engineers calibrate a hydrogen dirigible above a thunderstorm over the Alps as barometric pressure plummets. Ground every sentence in tangible instruments, wind, and weather."),
    ("adventure_verne", "Write a 350-word expedition log in the style of Jules Verne describing the first crossing of a subterranean salt sea lit by electrical discharges in the cavern ceiling."),
    ("adventure_verne", "Write a 350-word scene in the brisk, clockwork adventure style of Jules Verne: a traveler must cross a flooded railway bridge in northern India with twelve minutes left before the steamer departs."),
    ("adventure_verne", "Write a 350-word scientific adventure passage in the manner of Jules Verne cataloging strange pelagic creatures seen through thick crystal observation ports at dusk."),
    ("adventure_verne", "Write a 350-word passage in the voice of Jules Verne's Professor Aronnax examining a workshop hidden inside an island volcano where iron plates are forged by geothermal steam."),
    ("adventure_verne", "Write a 350-word maritime scene inspired by Jules Verne: a vessel trapped in shifting Antarctic pack ice hears the groan of pressure ridges closing around its oak ribs at midnight."),
    ("adventure_verne", "Write a 350-word scene inspired by Jules Verne: an astronomer calculates a lunar trajectory by lamplight while foundry workers cast a ninety-foot bronze cannon outside his window."),
    ("detective_doyle", "Write a 350-word detective scene in the crisp, deductive prose of Arthur Conan Doyle: an investigator examines a muddy watchmaker's workshop after a ciphered telegram arrives from Antwerp."),
    ("detective_doyle", "Write a 350-word dialogue-driven scene inspired by Arthur Conan Doyle: a visitor tries to conceal why their boots bear red clay and coal dust, and the detective quietly reconstructs their morning."),
    ("maritime_stevenson", "Write a 350-word sea scene inspired by Robert Louis Stevenson: a lookout spots an unmarked schooner ghosting through harbor fog on an outgoing tide, with tension built through sound and rigging."),
    ("maritime_melville", "Write a 350-word literary passage inspired by Herman Melville reflecting on the strange silence of a becalmed equatorial ocean at noon, using varied sentence rhythm and concrete detail."),
    ("gothic_shelley", "Write a 350-word atmospheric scene inspired by Mary Shelley: a natural philosopher watches dawn break over a glacier in Chamonix after a sleepless night of failed experiments."),
    ("modern_literary", "Write a 300-word scene about a retired watchmaker repairing a water-damaged marine chronometer for a stranger. Convey grief strictly through physical actions and dialogue subtext—never name the emotion."),
    ("modern_literary", "Write a 300-word scene set in an overnight freight train yard during a freezing rainstorm. Focus on sharp sensory details, varied sentence lengths, and zero purple prose."),
    ("modern_literary", "Write a 300-word dialogue between two architects arguing over whether to demolish an old stone lighthouse to build a radar tower. Each speaker should have a distinct cadence and unspoken motive."),
    ("modern_literary", "Write a 300-word first-person vignette from the perspective of a deep-sea cable repair technician splicing fiber optics on a pitching ship deck in the North Atlantic."),
    ("modern_literary", "Write a 300-word opening chapter of a hard sci-fi novel set inside a rotating asteroid drydock where gravity fades near the spindle. Show the physics casually through a mundane repair task."),
    ("modern_literary", "Write a 300-word scene in a quiet mountain observatory during a power outage when the backup generator coughs and dies. Build tension using only sound, temperature, and small movements."),
    ("modern_literary", "Write a 300-word portrait of a crowded night market in Taipei just before a typhoon makes landfall. Avoid adjectives where a strong noun or verb can do the work."),
    ("modern_literary", "Write a 300-word exchange between a veteran airline captain and a rookie first officer holding in a snowstorm pattern over Reykjavik with tight fuel reserves."),
    ("modern_literary", "Write a 300-word scene of a botanist discovering a surviving seed vault inside an abandoned Arctic weather station. Keep the prose sparse, tactile, and unsentimental."),
    ("modern_literary", "Write a 300-word story about two rival chess players sharing a late-night train compartment after a tournament tiebreak without mentioning the game until the final line."),
    ("modern_literary", "Write a 300-word scene about a lighthouse keeper automating the last kerosene Fresnel lens on a rocky coast in 1962. Focus on mechanical precision and quiet transition."),
    ("modern_literary", "Write a 300-word vignette describing a violin luthier choosing a slab of aged Bosnian maple in a dusty sawmill. Make the craft feel authentic and concrete."),
    ("modern_literary", "Write a 300-word scene set in a small desert radio-telescope control room when a routine calibration sweep returns a mathematically structured signal that turns out to have a surprising earthly cause."),
    ("modern_literary", "Write a 300-word letter from an 1890s cartographer explaining to the Royal Geographical Society why an island marked on three Admiralty charts does not exist."),
    ("modern_literary", "Write a 300-word scene of a subway track inspector walking the tunnels beneath Manhattan at 3 a.m. after a summer blackout."),
    ("modern_literary", "Write a 300-word short story where an antique bookbinder discovers penciled margin notes in a 1780 navigation manual that solve a family mystery."),
    ("modern_literary", "Write a 300-word scene of an alpine rescue pilot landing on a knife-edge ridge in crosswinds. Use tight, rhythmic prose that mirrors the pace of the maneuver."),
    ("essay_clarity", "Write a crisp 350-word essay in the clear, direct style of George Orwell explaining why plain concrete language beats corporate jargon when describing complex engineering failures."),
    ("essay_clarity", "Write a lucid 350-word essay on the beauty of mechanical clocks and why physical escapements still teach software engineers how to think about state machines."),
    ("essay_clarity", "Write a compelling 350-word essay on the history of marine chronometers and how John Harrison solved the longitude problem through stubborn craftsmanship."),
    ("essay_clarity", "Write an engaging 350-word popular-science piece explaining how deep-sea hydrothermal vents sustain ecosystems without sunlight—vivid, accurate, and free of textbook dryness."),
    ("essay_clarity", "Write a sharp 350-word essay about why great maps leave things out, comparing 16th-century portolan charts to modern transit diagrams."),
    ("essay_clarity", "Write a vivid 350-word narrative nonfiction sketch of the 1858 transatlantic telegraph cable expedition—combining engineering rigor with storytelling momentum."),
    ("essay_clarity", "Write a clear, memorable 350-word explanation of how Polynesian wayfinders read ocean swells and star compasses to cross thousands of miles of open Pacific."),
    ("essay_clarity", "Write a punchy 350-word essay on why constraints—like haiku syllables, 64 KB memory caps, or limited brass gears—often produce the most original designs."),
    ("rewrite_craft", "Rewrite this stiff corporate paragraph into vivid, natural, concrete prose without losing any factual detail:\n\n'Our cross-functional maritime robotics initiative successfully leveraged autonomous bathymetric sensor arrays to optimize deep-ocean terrain mapping deliverables across challenging abyssal environments, resulting in a 40% reduction in operational latency.'"),
    ("rewrite_craft", "Rewrite this cliché-ridden fantasy paragraph into sharp, grounded, sensory prose with zero clichés:\n\n'A palpable sense of dread echoed through the labyrinthine cavern as she delved deeper into the shadows. Shivers ran down her spine, a testament to the unwavering darkness that danced across the ancient walls like a sinister tapestry.'"),
    ("rewrite_craft", "Rewrite this bland science paragraph so it reads with the wonder and clarity of Jules Verne while staying 100% scientifically accurate:\n\n'Europa is a moon of Jupiter covered in a thick ice shell. Underneath the ice, tidal flexing from Jupiter creates enough heat to maintain a global liquid saltwater ocean that may be over 100 kilometers deep.'"),
    ("rewrite_craft", "Rewrite this flat dialogue scene so the conflict comes through subtext, pacing, and physical detail instead of characters explicitly stating their feelings:\n\n'\"I am very angry that you hid the expedition ledger from me,\" Thomas said angrily. \"I was afraid you would cancel the voyage because we are out of money,\" Elena replied nervously.'"),
    ("worldbuilding", "Write a 350-word field-guide entry for an imaginary deep-ocean bioluminescent cephalopod in the exact scientific-literary tone of a 19th-century naturalist aboard the Nautilus."),
    ("worldbuilding", "Write a 350-word architectural description of a floating wind-powered library moored in the Horse Latitudes, detailing its rigging, ballast, waterproofing, and reading rooms."),
    ("worldbuilding", "Write a 350-word travelogue excerpt visiting a cliffside geothermal city carved into basalt columns where brass pipes carry steam heat to terraced orchards."),
    ("worldbuilding", "Write a 350-word ship's log from a solar-sail clipper tacking between Venus and Earth, balancing orbital mechanics with lived human routine."),
    ("story_micro", "Write a complete 300-word mystery story set on a foggy ferry crossing where the solution hinges on a single overlooked acoustic detail."),
    ("story_micro", "Write a complete 300-word humorous story about an overly literal Victorian clockmaker commissioned to build a 'machine that saves time'."),
    ("story_micro", "Write a complete 300-word survival scene where a stranded polar surveyor uses basic physics and a pocket lens to signal a distant relief ship."),
    ("story_micro", "Write a complete 300-word scene where a blind piano tuner detects a structural flaw in a historic concert hall simply by listening to how a single C-sharp decays."),
]


def score_prose(text: str) -> tuple[bool, float]:
    """Return (clean, quality_score). Rejects AI-slop cliches and rewards rich, varied prose."""
    if not text or len(text) < 500 or len(text) > 4500:
        return False, -1.0
    if SLOP_RE.search(text):
        return False, -1.0
    words = re.findall(r"[A-Za-z']+", text.lower())
    if len(words) < 120:
        return False, -1.0
    # Repetition check
    trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    if len(set(trigrams)) / max(1, len(trigrams)) < 0.88:
        return False, -1.0
    # Lexical richness (root TTR)
    ttr = len(set(words)) / math.sqrt(len(words))
    # Sentence-length burstiness (std dev of sentence lengths — human prose varies short & long!)
    sents = [s.strip() for s in re.split(r"[.!?]+", text) if len(s.strip().split()) >= 2]
    if len(sents) < 5:
        return False, -1.0
    lens = [len(s.split()) for s in sents]
    mean_l = sum(lens) / len(lens)
    std_l = math.sqrt(sum((l - mean_l) ** 2 for l in lens) / len(lens))
    # Reward healthy burstiness (std ~ 5..14) + high root TTR
    burst_bonus = min(std_l, 14.0) / 14.0
    return True, ttr + 2.5 * burst_bonus


def clean_gutenberg_text(raw: str) -> list[str]:
    """Strip Gutenberg header/footer and return clean literary paragraphs."""
    m_start = re.search(r"\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK .*? \*\*\*", raw, re.IGNORECASE)
    m_end = re.search(r"\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK .*? \*\*\*", raw, re.IGNORECASE)
    body = raw[m_start.end() if m_start else 0 : m_end.start() if m_end else len(raw)]
    body = body.replace("\r\n", "\n")
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", body)]
    # Keep narrative paragraphs (no ALL-CAPS chapter headings or TOC lines)
    good = []
    for p in paras:
        if len(p) < 120 or len(p) > 1500:
            continue
        if p.isupper() or re.match(r"^(CHAPTER|PART|BOOK|VOLUME|LETTER)\b", p, re.IGNORECASE):
            continue
        if "gutenberg" in p.lower() or "illustration" in p.lower() or p.count("_") > 4:
            continue
        good.append(p)
    return good


async def fetch_public_domain_pairs(client: httpx.AsyncClient, out_list: list[dict], seed: int) -> None:
    """Pull authentic public-domain passages from Project Gutenberg and frame as style-conditioned craft pairs."""
    rng = random.Random(seed)
    for work in GUTENBERG_WORKS:
        try:
            r = await client.get(work["url"], follow_redirects=True)
            r.raise_for_status()
            paras = clean_gutenberg_text(r.text)
        except Exception as e:
            print(f"[gutenberg] skip {work['title']}: {e}", flush=True)
            continue
        if len(paras) < 20:
            continue
        # Sample 5 contiguous 2-3 paragraph passages (~320-520 words) from the middle 80% of the book
        lo, hi = int(len(paras) * 0.1), int(len(paras) * 0.9) - 4
        picked_starts = rng.sample(range(lo, max(lo + 1, hi)), k=min(6, max(1, hi - lo)))
        added = 0
        for s in picked_starts:
            if added >= 5:
                break
            chunk = "\n\n".join(paras[s : s + 3])
            wc = len(chunk.split())
            if not (220 <= wc <= 600):
                chunk = "\n\n".join(paras[s : s + 2])
                wc = len(chunk.split())
            if not (180 <= wc <= 620):
                continue
            # Use the opening clause as a natural continuation / style-study prompt
            first_sent = re.split(r"(?<=[.!?])\s+", chunk, maxsplit=1)
            if len(first_sent) != 2 or len(first_sent[1].split()) < 150:
                continue
            opener, continuation = first_sent[0].strip(), first_sent[1].strip()
            prompt = (
                f"Continue this passage in {work['style']}, keeping vivid sensory detail, "
                f"natural rhythm, and period authenticity:\n\n\"{opener}\""
            )
            out_list.append({
                "id": f"pd_pg{work['id']}_{s}",
                "source": f"gutenberg_pd_{work['author'].lower().replace(' ', '_')}",
                "license": "Public Domain (Project Gutenberg)",
                "author": work["author"],
                "title": work["title"],
                "gutenberg_id": work["id"],
                "effort": None,
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": continuation},
                ],
            })
            added += 1
        print(f"[gutenberg] {work['author']} - {work['title']}: {added} Public Domain passages", flush=True)


async def run_all(args) -> None:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd_rows: list[dict] = []

    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0)) as web:
        await fetch_public_domain_pairs(web, pd_rows, args.seed)

    # Best-of-4 Anti-Slop Creative Writing on Ring Two (or Ring One)
    sem = asyncio.Semaphore(args.concurrency)
    craft_rows: list[dict] = []
    t0 = time.perf_counter()

    limits = httpx.Limits(max_connections=args.concurrency + 4, max_keepalive_connections=args.concurrency + 4)
    async with httpx.AsyncClient(base_url=args.base_url, timeout=httpx.Timeout(180.0), limits=limits) as client:
        async def gen_one(idx: int, cat: str, prompt: str) -> None:
            temps = [0.7, 0.8, 0.9, 1.0][: args.k]
            use_think = (idx % 3 == 0)  # 1/3 with light planning think (effort=low), 2/3 Direct

            async def sample(tp: float) -> dict:
                async with sem:
                    body = {
                        "model": args.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 1800 if use_think else 1024,
                        "temperature": tp,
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
                    ok, sc = score_prose(content)
                    return {"ok": ok, "score": sc, "content": content, "reasoning": reasoning}

            cands = await asyncio.gather(*(sample(tp) for tp in temps))
            good = [c for c in cands if c["ok"]]
            if not good:
                return
            best = max(good, key=lambda c: c["score"])
            asst = {"role": "assistant", "content": best["content"]}
            if use_think and best["reasoning"]:
                asst["reasoning_content"] = best["reasoning"]
            craft_rows.append({
                "id": f"craft_{cat}_{idx:03d}",
                "source": f"literary_craft_{cat}",
                "license": "MIT (generated by DeepSeek-V4.1-Flash-1017)",
                "prose_score": round(best["score"], 3),
                "effort": 50 if (use_think and best["reasoning"]) else None,
                "messages": [{"role": "user", "content": prompt}, asst],
            })

        await asyncio.gather(*(gen_one(i, cat, pr) for i, (cat, pr) in enumerate(CRAFT_PROMPTS)))

    all_rows = pd_rows + craft_rows
    with out_path.open("w") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        f"[literary] DONE: {len(pd_rows)} Public Domain + {len(craft_rows)}/{len(CRAFT_PROMPTS)} "
        f"Best-of-{args.k} anti-slop craft rows -> {out_path} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=_os.environ.get("RING2_BASE_URL", "http://127.0.0.1:18092"))
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--out", default=str(_REPO_ROOT / "literary_traces/literary_craft.jsonl"))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20000)
    args = ap.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
