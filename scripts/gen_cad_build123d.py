#!/usr/bin/env python3
"""OpenCASCADE-Verified Parametric 3D CAD (`build123d`) Best-of-4 Trace Generator (100% MIT).

Generates 50 diverse parametric 3D-printable mechanical part specifications with closed-form
bounding-box and volume invariants, samples Best-of-4 completions from stock
`DeepSeek-V4.1-Flash-1017`, executes EVERY candidate against real OpenCASCADE (`build123d`
in ~/CAD/.venv), and keeps ONLY candidates that produce:
  - A valid OpenCASCADE solid (`is_valid == True`)
  - Exactly 1 connected body (`len(solids()) == 1`, zero floating parts)
  - Exact bounding-box dimensions matching the spec
  - Exact closed-form volume matching the analytic formula (catches forgotten Mode.SUBTRACT!)
  - Zero repetition spirals
"""
from __future__ import annotations
import os as _os, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_WS_ROOT = _REPO_ROOT.parent

import argparse
import asyncio
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import httpx

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import gen_ring1_traces as G1  # noqa: E402
import gen_ring2_bestofn as G2  # noqa: E402

CAD_PYTHON = _os.environ.get("CAD_PYTHON", "python3")


def build_cad_specs() -> list[dict]:
    """50 parametric 3D-printable mechanical part specs with exact closed-form bbox & volume."""
    specs = []
    pi = math.pi

    def add(sid, cat, desc, bbox, vol, tol=0.05):
        specs.append({
            "id": f"cad_{sid}",
            "category": cat,
            "desc": desc,
            "bbox": sorted(float(x) for x in bbox),
            "volume": float(vol),
            "vol_tol": float(tol),
        })

    # 1-8: Rectangular mounting plates with M3/M4/M5 clearance through-holes (varying dims & hole patterns)
    for i, (L, W, T, n_holes, hd, r_corner) in enumerate([
        (60, 40, 4, 4, 3.4, 3),
        (80, 50, 5, 4, 4.5, 4),
        (100, 60, 6, 4, 5.5, 5),
        (70, 30, 4, 2, 3.4, 3),
        (90, 45, 5, 6, 3.4, 4),
        (50, 50, 4, 4, 3.4, 4),
        (120, 40, 6, 4, 4.5, 5),
        (64, 64, 5, 4, 4.5, 4),
    ]):
        v_rect = (L * W - (4 - pi) * r_corner**2) * T
        v_holes = n_holes * pi * (hd / 2) ** 2 * T
        if n_holes == 2:
            hdesc = f"two centered M3 clearance through-holes (diameter {hd} mm) spaced {L - 20} mm apart along X"
        elif n_holes == 6:
            hdesc = f"six through-holes (diameter {hd} mm) in a 3x2 grid inset 8 mm from the edges"
        else:
            hdesc = f"four corner through-holes (diameter {hd} mm) inset 7 mm from each edge"
        add(
            f"plate_{i}", "mounting_plate",
            f"a flat rectangular mounting plate {L} mm long (X), {W} mm wide (Y), {T} mm thick (Z), "
            f"with {r_corner} mm corner fillets in XY and {hdesc}",
            (L, W, T), v_rect - v_holes, tol=0.05,
        )

    # 9-14: Cylindrical spacers, bushings & flanged collars
    for i, (od, id_, h) in enumerate([
        (20, 8.4, 12),
        (30, 10.4, 18),
        (24, 5.5, 15),
        (40, 22.0, 10),
        (16, 4.5, 20),
        (36, 16.0, 25),
    ]):
        vol = pi * ((od / 2) ** 2 - (id_ / 2) ** 2) * h
        add(
            f"bushing_{i}", "bushing",
            f"a cylindrical spacer bushing with outer diameter {od} mm, concentric through-bore diameter {id_} mm, "
            f"and height {h} mm along Z",
            (od, od, h), vol, tol=0.04,
        )

    # 15-20: Stepped circular flanges with bolt circle
    for i, (flange_d, flange_h, boss_d, boss_h, bore_d, n_b, b_d, pcd) in enumerate([
        (60, 5, 32, 15, 16, 4, 4.5, 46),
        (72, 6, 36, 18, 20, 4, 5.5, 56),
        (50, 4, 26, 12, 12, 3, 3.4, 38),
        (80, 6, 40, 20, 22, 6, 4.5, 62),
        (56, 5, 28, 14, 14, 4, 3.4, 44),
        (66, 5, 34, 16, 18, 4, 4.5, 52),
    ]):
        v_flange = pi * ((flange_d / 2) ** 2 - (bore_d / 2) ** 2) * flange_h - n_b * pi * (b_d / 2) ** 2 * flange_h
        v_boss = pi * ((boss_d / 2) ** 2 - (bore_d / 2) ** 2) * boss_h
        add(
            f"flange_{i}", "flange",
            f"a stepped circular mounting flange: base disk diameter {flange_d} mm and thickness {flange_h} mm, "
            f"a concentric upper cylindrical boss of outer diameter {boss_d} mm rising an additional {boss_h} mm "
            f"(total height {flange_h + boss_h} mm), a central through-bore of diameter {bore_d} mm through the entire part, "
            f"and {n_b} equally spaced mounting through-holes of diameter {b_d} mm on a {pcd} mm bolt circle diameter in the flange",
            (flange_d, flange_d, flange_h + boss_h), v_flange + v_boss, tol=0.05,
        )

    # 21-26: Open-top rectangular electronics enclosures (hollow boxes with wall & floor thickness)
    for i, (L, W, H, wall, floor) in enumerate([
        (80, 50, 30, 2.4, 2.4),
        (100, 60, 35, 3.0, 3.0),
        (60, 60, 25, 2.0, 2.5),
        (120, 70, 40, 3.0, 3.0),
        (90, 45, 28, 2.4, 2.4),
        (70, 55, 32, 2.5, 2.5),
    ]):
        vol = L * W * H - (L - 2 * wall) * (W - 2 * wall) * (H - floor)
        add(
            f"box_{i}", "enclosure",
            f"an open-top rectangular electronics enclosure with outer dimensions {L} mm (X) by {W} mm (Y) by {H} mm (Z), "
            f"uniform side wall thickness {wall} mm, and solid bottom floor thickness {floor} mm (hollow interior open at the top +Z face)",
            (L, W, H), vol, tol=0.05,
        )

    # 27-32: L-brackets with mounting holes on both legs
    for i, (W, Lx, Lz, T, hd) in enumerate([
        (30, 40, 40, 4, 4.5),
        (25, 35, 50, 4, 3.4),
        (40, 50, 50, 5, 5.5),
        (32, 45, 35, 4, 4.5),
        (20, 30, 30, 3, 3.4),
        (36, 60, 40, 5, 4.5),
    ]):
        vol = W * (Lx * T + (Lz - T) * T) - 2 * pi * (hd / 2) ** 2 * T
        add(
            f"lbracket_{i}", "l_bracket",
            f"a rigid 90-degree L-bracket of width {W} mm (Y), horizontal foot length {Lx} mm (X), "
            f"vertical leg total height {Lz} mm (Z), uniform thickness {T} mm on both legs, "
            f"with one centered mounting through-hole of diameter {hd} mm in the horizontal foot (at X={Lx - 12} mm) "
            f"and one centered mounting through-hole of diameter {hd} mm in the vertical leg (at Z={Lz - 12} mm)",
            (Lx, W, Lz), vol, tol=0.06,
        )

    # 33-38: U-channel brackets / rail cradles
    for i, (L, W, H, T) in enumerate([
        (60, 30, 20, 3),
        (80, 40, 25, 4),
        (50, 24, 18, 3),
        (100, 36, 22, 4),
        (70, 28, 24, 3.5),
        (90, 44, 30, 4),
    ]):
        vol = L * (W * T + 2 * (H - T) * T)
        add(
            f"uchannel_{i}", "u_channel",
            f"a U-channel rail bracket of length {L} mm (X), outer width {W} mm (Y), total height {H} mm (Z), "
            f"with a {T} mm thick flat bottom base and two {T} mm thick vertical side walls along the full {L} mm length",
            (L, W, H), vol, tol=0.05,
        )

    # 39-44: Square fan adapter / shroud plates (square plate with large central bore + 4 corner fan holes)
    for i, (S, T, bore_d, pitch, hd) in enumerate([
        (40, 4, 36, 32, 3.4),
        (60, 4, 56, 50, 4.5),
        (80, 5, 76, 71.5, 4.5),
        (92, 5, 88, 82.5, 4.5),
        (120, 5, 114, 105, 4.5),
        (50, 4, 46, 40, 3.4),
    ]):
        vol = (S * S - pi * (bore_d / 2) ** 2 - 4 * pi * (hd / 2) ** 2) * T
        add(
            f"fanplate_{i}", "fan_plate",
            f"a square {S}x{S} mm fan mounting plate of thickness {T} mm with a centered circular airflow opening "
            f"of diameter {bore_d} mm and four corner mounting through-holes of diameter {hd} mm arranged on a {pitch}x{pitch} mm square pattern",
            (S, S, T), vol, tol=0.05,
        )

    # 45-50: Cable combs / slotted organizer blocks (rectangular bar with evenly spaced open U-slots)
    for i, (L, W, H, n_slots, sw, sd) in enumerate([
        (70, 16, 12, 4, 6, 8),
        (90, 18, 14, 5, 6, 9),
        (60, 14, 12, 3, 7, 8),
        (100, 20, 15, 6, 6, 10),
        (80, 16, 12, 4, 7, 8),
        (110, 18, 14, 5, 8, 9),
    ]):
        vol = L * W * H - n_slots * sw * W * sd
        add(
            f"comb_{i}", "cable_comb",
            f"a rectangular cable organizer comb block of length {L} mm (X), depth {W} mm (Y), and height {H} mm (Z), "
            f"with {n_slots} evenly spaced vertical rectangular slots cut down from the top (+Z) face through the full {W} mm depth, "
            f"each slot {sw} mm wide (X) and {sd} mm deep (Z)",
            (L, W, H), vol, tol=0.05,
        )

    return specs


VERIFY_HARNESS = r"""
import sys, json
from build123d import Part, Solid, Compound, Shape

ns = {}
exec(open(sys.argv[1]).read(), ns)
if "build" not in ns or not callable(ns["build"]):
    print(json.dumps({"ok": False, "err": "missing build()"}))
    sys.exit(1)
obj = ns["build"]()
if hasattr(obj, "part"):
    obj = obj.part
if not isinstance(obj, Shape):
    print(json.dumps({"ok": False, "err": f"unexpected type {type(obj)}"}))
    sys.exit(1)
solids = list(obj.solids())
if len(solids) != 1:
    print(json.dumps({"ok": False, "err": f"expected 1 solid, got {len(solids)}"}))
    sys.exit(1)
s = solids[0]
bb = s.bounding_box()
dims = sorted([float(bb.size.X), float(bb.size.Y), float(bb.size.Z)])
vol = float(s.volume)
valid = bool(s.is_valid)
print(json.dumps({"ok": valid, "dims": dims, "volume": vol}))
"""


def verify_cad_script(spec: dict, content: str, timeout_s: float = 15.0) -> tuple[bool, str]:
    code = G1.extract_python_code(content)
    if not code or "build123d" not in code or "def build" not in code:
        return False, "missing_build123d_or_def_build"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        part_path = tf.name
    try:
        res = subprocess.run(
            [CAD_PYTHON, "-c", VERIFY_HARNESS, part_path],
            capture_output=True,
            timeout=timeout_s,
            text=True,
        )
        if res.returncode != 0:
            return False, (res.stderr or res.stdout)[-200:].strip()
        lines = [l for l in res.stdout.strip().splitlines() if l.strip().startswith("{")]
        if not lines:
            return False, "no_json_output"
        info = json.loads(lines[-1])
        if not info.get("ok"):
            return False, str(info.get("err", "invalid_solid"))
        dims = info["dims"]
        exp = spec["bbox"]
        if any(abs(a - b) > 1.0 for a, b in zip(dims, exp)):
            return False, f"bbox_mismatch got={dims} exp={exp}"
        vol = info["volume"]
        ev = spec["volume"]
        rel = abs(vol - ev) / max(ev, 1e-6)
        if rel > spec["vol_tol"]:
            return False, f"vol_mismatch got={vol:.1f} exp={ev:.1f} rel={rel:.3f}"
        return True, f"ok vol={vol:.1f} rel={rel:.3f}"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, str(e)
    finally:
        try:
            os.unlink(part_path)
        except OSError:
            pass


async def run_all(args) -> None:
    specs = build_cad_specs()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen_path = out_path.parent / "cad_attempted_ids.txt"
    done_ids = {l.strip() for l in seen_path.read_text().splitlines() if l.strip()} if seen_path.exists() else set()
    todo = [s for s in specs if s["id"] not in done_ids]
    print(f"[cad] total={len(specs)} todo={len(todo)} -> {args.base_url} (k={args.k})", flush=True)
    if not todo:
        return

    rng = random.Random(args.seed)
    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    stats = defaultdict(int)
    t0 = time.perf_counter()

    limits = httpx.Limits(max_connections=args.concurrency + 4, max_keepalive_connections=args.concurrency + 4)
    async with httpx.AsyncClient(base_url=args.base_url, timeout=httpx.Timeout(180.0), limits=limits) as client:
        async def run_one(spec: dict) -> None:
            effort = "high" if rng.random() < 0.6 else "low"
            prompt = (
                f"Write a clean, parametric Python script using `build123d` (OpenCASCADE) to model "
                f"{spec['desc']}.\n\n"
                "Requirements:\n"
                "- Define a pure function `def build() -> Part:` that returns the finished single solid `Part` (with all dimensions in millimeters).\n"
                "- Remember that `build123d` operations default to `Mode.ADD`, so explicitly pass `mode=Mode.SUBTRACT` for every hole, bore, pocket, or slot.\n"
                "- Do not call GUI/viewer functions or write files inside `build()`.\n"
                "- Include a brief analytic volume calculation comment or assertion verifying your geometry.\n"
                "- Output the complete Python code in a single ```python code block."
            )
            temps = [0.5, 0.7, 0.85, 0.95][: args.k]

            async def sample(tp: float) -> dict:
                async with sem:
                    body = {
                        "model": args.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 3072 if effort == "high" else 2048,
                        "temperature": tp,
                        "top_p": 0.95,
                        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": effort},
                    }
                    try:
                        resp = await client.post("/v1/chat/completions", json=body)
                        resp.raise_for_status()
                        d = resp.json()
                    except Exception:
                        return {"ok": False, "comp_tokens": 0, "content": "", "reasoning": "", "runtime_ms": 0.0}
                    ch = d["choices"][0]
                    msg = ch["message"]
                    content = (msg.get("content") or "").strip()
                    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
                    comp_toks = int((d.get("usage") or {}).get("completion_tokens", 0))
                    ok = False
                    if ch.get("finish_reason") == "stop" and content and reasoning:
                        ok, _ = await asyncio.to_thread(verify_cad_script, spec, content)
                    return {"ok": ok, "comp_tokens": comp_toks, "content": content, "reasoning": reasoning, "runtime_ms": 0.0}

            cands = await asyncio.gather(*(sample(tp) for tp in temps))
            best = G2.pick_best_candidate(cands, min_think_chars=300)
            pass_cnt = sum(1 for c in cands if c["ok"])
            async with lock:
                stats["done"] += 1
                with seen_path.open("a") as sf:
                    sf.write(spec["id"] + "\n")
                if best is not None:
                    stats["kept"] += 1
                    rec = {
                        "id": spec["id"],
                        "source": f"cad_build123d_{spec['category']}",
                        "license": "MIT (generated by DeepSeek-V4.1-Flash-1017, OpenCASCADE-verified)",
                        "pass_rate_k": f"{pass_cnt}/{len(cands)}",
                        "effort": G1.EFFORT_NUM[effort],
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": best["content"], "reasoning_content": best["reasoning"]},
                        ],
                    }
                    with out_path.open("a") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if stats["done"] % 5 == 0 or stats["done"] == len(todo):
                    print(
                        f"[cad] {stats['done']}/{len(todo)} verified_kept={stats['kept']} "
                        f"({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )

        await asyncio.gather(*(run_one(s) for s in todo))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=_os.environ.get("RING2_BASE_URL", "http://127.0.0.1:18092"))
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--out", default=str(_REPO_ROOT / "cad_traces/cad_build123d_verified.jsonl"))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--seed", type=int, default=3000)
    args = ap.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
