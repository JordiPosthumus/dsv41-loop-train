#!/usr/bin/env python3
"""100% MIT-licensed Game Dev & Long-Context Mini-Repo Procedural Generator (v3).

Generates fresh, parametrically varied game development, 2D/3D math & physics,
performance optimization, and long-context multi-file mini-repo audit tasks paired
with deterministic execution verifiers and gold reference solutions.

Domains (100% original procedural Python / Node.js, MIT license):
  1. gameloop_audit     : Deterministic fixed-timestep ECS game-loop & state-machine bug audit
                          (fixed-dt clamping, coyote-time & jump input buffer, deferred destroy,
                          buff stacking order, pause/resume cooldown preservation).
  2. math_physics_ai    : 3D Ray-AABB slab + Ray-Sphere intersection + Weighted A* grid pathfinding
                          with corner-cutting prohibition and deterministic tie-breaking.
  3. perf_spatial       : O(N^2) -> Spatial Hash Grid broadphase collision optimization
                          enforcing BOTH bit-exact identical pairs AND >= 5x wall-clock speedup.
  4. longctx_repo_audit : Multi-file 7-module game mini-repo (~8K-14K tokens) with 3 coupled
                          cross-file bugs spanning constants, ECS, inventory, combat, scheduler,
                          and save/load serialization — directly trains L24/28/32 sparse indexers!

License: MIT.
"""
from __future__ import annotations

import json
import math
import random
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any


def extract_python_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return max(blocks, key=len).strip()
    if "def " in (text or "") or "class " in (text or ""):
        return (text or "").strip()
    return None


def extract_named_files(text: str) -> dict[str, str]:
    """Extract ```python # filename.py ...``` or `### filename.py` fenced blocks."""
    files: dict[str, str] = {}
    # Pattern 1: heading/label followed by fenced block
    pat1 = re.finditer(
        r"(?:^|\n)(?:#+\s*|File:\s*)`?([a-zA-Z0-9_.-]+\.py)`?[^\n]*\n```(?:python|py)?\s*\n(.*?)```",
        text or "",
        flags=re.DOTALL | re.IGNORECASE,
    )
    for m in pat1:
        files[m.group(1).strip()] = m.group(2).strip() + "\n"
    # Pattern 2: first line inside fence is `# file: foo.py` or `# foo.py`
    pat2 = re.finditer(r"```(?:python|py)?\s*\n#\s*(?:file:\s*)?([a-zA-Z0-9_.-]+\.py)\s*\n(.*?)```", text or "", flags=re.DOTALL)
    for m in pat2:
        files[m.group(1).strip()] = m.group(2).strip() + "\n"
    return files


def run_python_harness(files: dict[str, str], harness: str, timeout: float = 15.0) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="v3_game_") as td:
        td_p = Path(td)
        for fname, content in files.items():
            fp = td_p / fname
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")
        (td_p / "test_harness.py").write_text(harness, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(td_p / "test_harness.py")],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, f"timeout>{timeout}s"
        if proc.returncode == 0:
            return True, proc.stdout.strip()[-240:] or "PASS"
        err = (proc.stderr or proc.stdout or "").strip()
        return False, err[-450:]


# ---------------------------------------------------------------------------
# Family 1: Deterministic Fixed-Timestep Game Loop & Input-Buffer Audit
# ---------------------------------------------------------------------------

def gen_gameloop_audit_task(rng: random.Random, idx: int) -> dict[str, Any]:
    fixed_dt = rng.choice([0.02, 0.025, 0.05])
    max_frame_dt = round(fixed_dt * rng.choice([4, 5]), 4)
    coyote_ticks = rng.choice([3, 4, 5])
    buffer_ticks = rng.choice([3, 4, 5])
    jump_vy = rng.choice([8.0, 9.5, 11.0])
    gravity = rng.choice([20.0, 24.0, 28.0])

    gold_code = textwrap.dedent(f"""\
        class PlayerSim:
            FIXED_DT = {fixed_dt}
            MAX_FRAME_DT = {max_frame_dt}
            COYOTE_TICKS = {coyote_ticks}
            BUFFER_TICKS = {buffer_ticks}
            JUMP_VY = {jump_vy}
            GRAVITY = {gravity}

            def __init__(self):
                self.y = 0.0
                self.vy = 0.0
                self.grounded = True
                self.coyote = self.COYOTE_TICKS
                self.jump_buf = 0
                self.dash_cd = 0.0
                self.paused = False
                self.acc = 0.0
                self.ticks = 0
                self.jumps = 0
                self.dashes = 0
                self.buffs = []  # list of [name, mult, remaining_ticks]

            def add_buff(self, name: str, mult: float, duration_ticks: int) -> None:
                # Refresh existing buff duration (take max) instead of duplicate stacking
                for b in self.buffs:
                    if b[0] == name:
                        b[1] = mult
                        b[2] = max(b[2], int(duration_ticks))
                        return
                self.buffs.append([name, float(mult), int(duration_ticks)])

            def effective_jump_vy(self) -> float:
                m = 1.0
                for _, mult, _ in self.buffs:
                    m *= mult
                return self.JUMP_VY * m

            def step_frame(self, frame_dt: float, jump_pressed: bool = False, dash_pressed: bool = False, ground_y: float = 0.0) -> dict:
                if self.paused:
                    return self.snapshot()

                clamped_dt = min(max(0.0, float(frame_dt)), self.MAX_FRAME_DT)
                self.acc += clamped_dt

                # Queue inputs once per frame into fixed-tick buffers
                if jump_pressed:
                    self.jump_buf = self.BUFFER_TICKS

                dash_req = bool(dash_pressed)
                while self.acc + 1e-12 >= self.FIXED_DT:
                    self.acc -= self.FIXED_DT
                    self.ticks += 1

                    if self.dash_cd > 0.0:
                        self.dash_cd = max(0.0, self.dash_cd - self.FIXED_DT)

                    if dash_req and self.dash_cd <= 1e-12:
                        self.dashes += 1
                        self.dash_cd = 0.5
                    dash_req = False

                    if self.grounded:
                        self.coyote = self.COYOTE_TICKS
                    elif self.coyote > 0:
                        self.coyote -= 1

                    # Consume buffered jump if coyote window is still active
                    if self.jump_buf > 0 and self.coyote > 0:
                        self.vy = self.effective_jump_vy()
                        self.grounded = False
                        self.coyote = 0
                        self.jump_buf = 0
                        self.jumps += 1
                    elif self.jump_buf > 0:
                        self.jump_buf -= 1

                    # Integrate physics (semi-implicit Euler)
                    if not self.grounded:
                        self.vy -= self.GRAVITY * self.FIXED_DT
                        self.y += self.vy * self.FIXED_DT
                        if self.y <= ground_y and self.vy <= 0.0:
                            self.y = ground_y
                            self.vy = 0.0
                            self.grounded = True

                    # Tick buffs and defer removal safely (no mutation while iterating)
                    next_buffs = []
                    for b in self.buffs:
                        b[2] -= 1
                        if b[2] > 0:
                            next_buffs.append(b)
                    self.buffs = next_buffs

                return self.snapshot()

            def snapshot(self) -> dict:
                return {{
                    "y": round(self.y, 6),
                    "vy": round(self.vy, 6),
                    "grounded": self.grounded,
                    "ticks": self.ticks,
                    "jumps": self.jumps,
                    "dashes": self.dashes,
                    "dash_cd": round(self.dash_cd, 6),
                    "active_buffs": sorted((b[0], b[2]) for b in self.buffs),
                }}
    """)

    buggy_code = textwrap.dedent(f"""\
        class PlayerSim:
            FIXED_DT = {fixed_dt}
            MAX_FRAME_DT = {max_frame_dt}
            COYOTE_TICKS = {coyote_ticks}
            BUFFER_TICKS = {buffer_ticks}
            JUMP_VY = {jump_vy}
            GRAVITY = {gravity}

            def __init__(self):
                self.y = 0.0
                self.vy = 0.0
                self.grounded = True
                self.coyote = self.COYOTE_TICKS
                self.jump_buf = 0
                self.dash_cd = 0.0
                self.paused = False
                self.acc = 0.0
                self.ticks = 0
                self.jumps = 0
                self.dashes = 0
                self.buffs = []

            def add_buff(self, name: str, mult: float, duration_ticks: int) -> None:
                self.buffs.append([name, float(mult), int(duration_ticks)])

            def effective_jump_vy(self) -> float:
                m = 1.0
                for _, mult, _ in self.buffs:
                    m += (mult - 1.0)
                return self.JUMP_VY * m

            def step_frame(self, frame_dt: float, jump_pressed: bool = False, dash_pressed: bool = False, ground_y: float = 0.0) -> dict:
                if self.paused:
                    self.dash_cd = max(0.0, self.dash_cd - frame_dt)
                    return self.snapshot()

                self.acc += frame_dt  # Bug: unclamped spiral of death!
                while self.acc >= self.FIXED_DT:
                    self.acc -= self.FIXED_DT
                    self.ticks += 1

                    if dash_pressed and self.dash_cd <= 0.0:
                        self.dashes += 1
                        self.dash_cd = 0.5
                    self.dash_cd = max(0.0, self.dash_cd - self.FIXED_DT)

                    if jump_pressed and self.grounded:
                        self.vy = self.effective_jump_vy()
                        self.grounded = False
                        self.jumps += 1

                    if not self.grounded:
                        self.y += self.vy * self.FIXED_DT
                        self.vy -= self.GRAVITY * self.FIXED_DT
                        if self.y <= ground_y:
                            self.y = ground_y
                            self.vy = 0.0
                            self.grounded = True

                    for b in self.buffs:
                        b[2] -= 1
                        if b[2] <= 0:
                            self.buffs.remove(b)

                return self.snapshot()

            def snapshot(self) -> dict:
                return {{
                    "y": round(self.y, 6),
                    "vy": round(self.vy, 6),
                    "grounded": self.grounded,
                    "ticks": self.ticks,
                    "jumps": self.jumps,
                    "dashes": self.dashes,
                    "dash_cd": round(self.dash_cd, 6),
                    "active_buffs": sorted((b[0], b[2]) for b in self.buffs),
                }}
    """)

    # Scripted deterministic replay covering lag spike, pause, buff refresh, coyote, buffer
    script = []
    for f in range(45):
        dt = rng.choice([fixed_dt * 0.6, fixed_dt * 1.2, fixed_dt * 2.3, max_frame_dt * 2.5 if f == 17 else fixed_dt])
        jp = (f in (3, 12, 24, 33))
        dp = (f in (5, 16, 28))
        pause_toggle = (f == 20, f == 22)
        buff_ev = ("spring", 1.25, 10) if f in (2, 6) else (("wind", 1.15, 8) if f == 4 else None)
        ground_y = -2.0 if 10 <= f <= 13 else 0.0
        script.append({"dt": round(dt, 5), "jp": jp, "dp": dp, "pause_on": pause_toggle[0], "pause_off": pause_toggle[1], "buff": buff_ev, "gy": ground_y})

    ns: dict[str, Any] = {}
    exec(gold_code, ns)
    sim = ns["PlayerSim"]()
    expected_trace = []
    for ev in script:
        if ev["pause_on"]:
            sim.paused = True
        if ev["pause_off"]:
            sim.paused = False
        if ev["buff"] is not None:
            sim.add_buff(*ev["buff"])
        expected_trace.append(sim.step_frame(ev["dt"], ev["jp"], ev["dp"], ev["gy"]))

    prompt = textwrap.dedent(f"""\
        Audit and repair the buggy deterministic fixed-timestep platformer engine `PlayerSim` below.

        Exact specification:
        1. **Pause isolation:** When `self.paused` is True, `step_frame` must NOT advance `acc`, `dash_cd`, `buffs`, or physics — return `self.snapshot()` immediately.
        2. **Spiral-of-death clamp:** Clamp `frame_dt` to `[0.0, MAX_FRAME_DT]` before adding to `self.acc`. Step while `self.acc + 1e-12 >= FIXED_DT`.
        3. **Per-frame input consumption & Jump Input Buffer + Coyote Time:**
           - If `jump_pressed` is True on this frame, set `self.jump_buf = BUFFER_TICKS` once before the fixed-step loop.
           - `dash_pressed` is latched into a per-frame `dash_req` boolean and cleared after the FIRST fixed tick of the frame.
           - Inside each tick (in this exact order):
             a. Decrement `dash_cd = max(0.0, dash_cd - FIXED_DT)`; if `dash_req and dash_cd <= 1e-12`, increment `dashes` and set `dash_cd = 0.5`; clear `dash_req = False`.
             b. If `grounded`, set `coyote = COYOTE_TICKS`; else if `coyote > 0`, decrement `coyote -= 1`.
             c. If `jump_buf > 0 and coyote > 0`: trigger jump (`vy = effective_jump_vy()`, `grounded = False`, `coyote = 0`, `jump_buf = 0`, `jumps += 1`); else if `jump_buf > 0`: `jump_buf -= 1`.
             d. Semi-implicit Euler integration when not grounded: `vy -= GRAVITY * FIXED_DT`, then `y += vy * FIXED_DT`. Land when `y <= ground_y and vy <= 0.0` (`y = ground_y`, `vy = 0.0`, `grounded = True`).
             e. Decrement every buff's remaining ticks by 1 and keep only buffs with `remaining_ticks > 0` without mutating the list in-place while iterating.
        4. **Buff stacking:**
           - `add_buff(name, mult, duration_ticks)`: if a buff with `name` already exists, update its `mult` and set `duration = max(existing, duration_ticks)` (do NOT duplicate).
           - `effective_jump_vy()`: multiply `JUMP_VY` by the **product** of all active buff multipliers.

        Buggy starter code:
        ```python
        {buggy_code.strip()}
        ```

        Return a single self-contained Python code block with the repaired `PlayerSim`.
    """)

    harness = textwrap.dedent(f"""\
        import json
        from solution import PlayerSim

        script = json.loads({repr(json.dumps(script))})
        expected = json.loads({repr(json.dumps(expected_trace))})
        sim = PlayerSim()
        for i, (ev, exp) in enumerate(zip(script, expected)):
            if ev["pause_on"]:
                sim.paused = True
            if ev["pause_off"]:
                sim.paused = False
            if ev["buff"] is not None:
                sim.add_buff(*ev["buff"])
            got = json.loads(json.dumps(sim.step_frame(ev["dt"], ev["jp"], ev["dp"], ev["gy"])))
            assert got == exp, f"Frame {{i}} mismatch:\\ngot={{got}}\\nexp={{exp}}"
        print("PASS")
    """)

    return {
        "id": f"v3_game_loop_{idx:04d}",
        "domain": "gamedev",
        "family": "gameloop_audit",
        "prompt": prompt,
        "gold_code": gold_code,
        "buggy_code": buggy_code,
        "harness": harness,
        "license": "MIT",
        "meta": {"fixed_dt": fixed_dt, "coyote_ticks": coyote_ticks, "buffer_ticks": buffer_ticks},
    }


# ---------------------------------------------------------------------------
# Family 2: 3D Ray-AABB + Weighted A* Pathfinding (No Corner-Cutting)
# ---------------------------------------------------------------------------

def gen_math_physics_ai_task(rng: random.Random, idx: int) -> dict[str, Any]:
    diag_cost = round(rng.choice([1.41421356, 1.5]), 8)

    gold_code = textwrap.dedent(f"""\
        import heapq
        import math

        def ray_aabb_intersect(origin: tuple[float, float, float], direction: tuple[float, float, float],
                               box_min: tuple[float, float, float], box_max: tuple[float, float, float]) -> float | None:
            tmin = 0.0
            tmax = float("inf")
            for i in range(3):
                o = origin[i]
                d = direction[i]
                bmin = box_min[i]
                bmax = box_max[i]
                if abs(d) < 1e-12:
                    if o < bmin or o > bmax:
                        return None
                else:
                    inv = 1.0 / d
                    t1 = (bmin - o) * inv
                    t2 = (bmax - o) * inv
                    if t1 > t2:
                        t1, t2 = t2, t1
                    if t1 > tmin:
                        tmin = t1
                    if t2 < tmax:
                        tmax = t2
                    if tmin > tmax:
                        return None
            if tmax < 0.0:
                return None
            return tmin

        def astar_grid(grid: list[list[float]], start: tuple[int, int], goal: tuple[int, int]) -> tuple[float, list[tuple[int, int]]] | None:
            \"\"\"Weighted 8-direction A* on grid where value <= 0 means blocked wall,
            value > 0 is the step traversal multiplier for entering that cell.
            Diagonal moves are prohibited if EITHER adjacent cardinal cell is blocked (no corner-cutting).
            Step cost entering (nr, nc) is base_step * grid[nr][nc], where base_step = 1.0 (cardinal) or {diag_cost} (diagonal).
            \"\"\"
            rows = len(grid)
            cols = len(grid[0])
            sr, sc = start
            gr, gc = goal
            if grid[sr][sc] <= 0 or grid[gr][gc] <= 0:
                return None
            min_w = min(v for row in grid for v in row if v > 0)

            def h(r: int, c: int) -> float:
                dr = abs(r - gr)
                dc = abs(c - gc)
                return min_w * (({diag_cost} - 1.0) * min(dr, dc) + max(dr, dc))

            pq = [(h(sr, sc), 0.0, sr, sc)]
            g_score = {{(sr, sc): 0.0}}
            parent = {{}}
            dirs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                    (-1, -1, {diag_cost}), (-1, 1, {diag_cost}), (1, -1, {diag_cost}), (1, 1, {diag_cost})]

            while pq:
                f, g, r, c = heapq.heappop(pq)
                if g > g_score.get((r, c), float("inf")) + 1e-12:
                    continue
                if (r, c) == (gr, gc):
                    path = []
                    cur = (r, c)
                    while cur != (sr, sc):
                        path.append(cur)
                        cur = parent[cur]
                    path.append((sr, sc))
                    path.reverse()
                    return round(g, 6), path
                for dr, dc, base_step in dirs:
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < rows and 0 <= nc < cols):
                        continue
                    w = grid[nr][nc]
                    if w <= 0:
                        continue
                    # Prohibit diagonal corner-cutting
                    if dr != 0 and dc != 0:
                        if grid[r + dr][c] <= 0 or grid[r][c + dc] <= 0:
                            continue
                    ng = g + base_step * w
                    if ng + 1e-12 < g_score.get((nr, nc), float("inf")):
                        g_score[(nr, nc)] = ng
                        parent[(nr, nc)] = (r, c)
                        heapq.heappush(pq, (ng + h(nr, nc), ng, nr, nc))
            return None
    """)

    # Build test rays & grids
    rays = []
    for _ in range(18):
        bmin = tuple(round(rng.uniform(-5, 2), 2) for _ in range(3))
        bmax = tuple(round(bmin[i] + rng.uniform(1.0, 5.0), 2) for i in range(3))
        orig = tuple(round(rng.uniform(-8, 8), 2) for _ in range(3))
        dvec = tuple(round(rng.uniform(-2, 2), 2) for _ in range(3))
        if all(abs(x) < 0.05 for x in dvec):
            dvec = (1.0, 0.0, 0.0)
        rays.append((orig, dvec, bmin, bmax))
    # Explicit edge cases: parallel outside, parallel inside, origin inside box, pointing away
    rays.extend([
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)),
        ((-5.0, 0.5, 0.5), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (2.0, 2.0, 2.0)),
        ((-5.0, 5.0, 0.5), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (2.0, 2.0, 2.0)),
        ((5.0, 0.5, 0.5), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (2.0, 2.0, 2.0)),
    ])

    grids = []
    for g_i in range(4):
        rows, cols = 10, 12
        grid = [[0.0 if rng.random() < 0.24 else float(rng.choice([1.0, 1.0, 2.0, 3.0])) for _ in range(cols)] for _ in range(rows)]
        grid[0][0] = 1.0
        grid[rows - 1][cols - 1] = 1.0
        grids.append((grid, (0, 0), (rows - 1, cols - 1)))

    ns: dict[str, Any] = {}
    exec(gold_code, ns)
    exp_rays = [ns["ray_aabb_intersect"](*r) for r in rays]
    exp_costs = [None if res is None else res[0] for res in (ns["astar_grid"](*g) for g in grids)]

    prompt = textwrap.dedent(f"""\
        Implement two pure-Python game math/AI routines:
        1. `ray_aabb_intersect(origin, direction, box_min, box_max) -> float | None`:
           - 3D slab-method intersection for ray `P(t) = origin + t * direction`, `t >= 0`.
           - Handle parallel axes (`abs(d) < 1e-12`) cleanly without division by zero.
           - If `origin` is already inside the AABB, return `0.0`.
           - If the box is strictly behind the ray or missed, return `None`.
        2. `astar_grid(grid, start, goal) -> tuple[float, list[tuple[int, int]]] | None`:
           - Weighted 8-direction A* on a 2D `grid` of floats where `<= 0` is an impassable wall
             and `> 0` is the traversal weight of entering that cell.
           - Cardinal base step = `1.0`; diagonal base step = `{diag_cost}`.
           - Cost to move from `(r, c)` to `(nr, nc)` is `base_step * grid[nr][nc]`.
           - **No corner-cutting:** diagonal move `(r+dr, c+dc)` is ONLY legal if BOTH `(r+dr, c)` AND `(r, c+dc)` have `grid > 0`.
           - Return `(round(total_cost, 6), path)` from `start` to `goal` inclusive, or `None` if unreachable.

        Return a single self-contained Python code block.
    """)

    harness = textwrap.dedent(f"""\
        import json, math
        from solution import ray_aabb_intersect, astar_grid

        rays = json.loads({repr(json.dumps(rays))})
        exp_rays = json.loads({repr(json.dumps(exp_rays))})
        for i, (r, exp) in enumerate(zip(rays, exp_rays)):
            got = ray_aabb_intersect(*r)
            if exp is None:
                assert got is None, f"ray {{i}}: expected None got {{got}}"
            else:
                assert got is not None and math.isclose(got, exp, rel_tol=1e-7, abs_tol=1e-7), f"ray {{i}}: {{got}} vs {{exp}}"

        grids = json.loads({repr(json.dumps(grids))})
        exp_costs = json.loads({repr(json.dumps(exp_costs))})
        for i, ((grid, start, goal), exp_c) in enumerate(zip(grids, exp_costs)):
            res = astar_grid(grid, tuple(start), tuple(goal))
            if exp_c is None:
                assert res is None, f"grid {{i}}: expected None got {{res}}"
            else:
                cost, path = res
                assert math.isclose(cost, exp_c, abs_tol=1e-5), f"grid {{i}} cost {{cost}} vs {{exp_c}}"
                assert path[0] == tuple(start) and path[-1] == tuple(goal)
                # Verify path legality & cost recomputation
                acc = 0.0
                for (r1, c1), (r2, c2) in zip(path, path[1:]):
                    dr, dc = r2 - r1, c2 - c1
                    assert max(abs(dr), abs(dc)) == 1
                    assert grid[r2][c2] > 0
                    if dr != 0 and dc != 0:
                        assert grid[r1 + dr][c1] > 0 and grid[r1][c1 + dc] > 0, "Illegal corner cut!"
                        acc += {diag_cost} * grid[r2][c2]
                    else:
                        acc += 1.0 * grid[r2][c2]
                assert math.isclose(acc, exp_c, abs_tol=1e-5), f"recomputed cost {{acc}} vs {{exp_c}}"
        print("PASS")
    """)

    return {
        "id": f"v3_game_mathai_{idx:04d}",
        "domain": "gamedev",
        "family": "math_physics_ai",
        "prompt": prompt,
        "gold_code": gold_code,
        "buggy_code": "def ray_aabb_intersect(*a,**k): return None\ndef astar_grid(*a,**k): return None\n",
        "harness": harness,
        "license": "MIT",
        "meta": {"diag_cost": diag_cost},
    }


# ---------------------------------------------------------------------------
# Family 3: Perf Optimization — O(N^2) -> Spatial Hash Grid (>= 5x Speedup!)
# ---------------------------------------------------------------------------

def gen_perf_spatial_task(rng: random.Random, idx: int) -> dict[str, Any]:
    world_size = rng.choice([800.0, 1000.0, 1200.0])
    n_entities = rng.choice([2200, 2600, 3000])
    max_radius = rng.choice([4.0, 5.0, 6.0])

    naive_code = textwrap.dedent("""\
        def find_overlapping_pairs(entities: list[tuple[int, float, float, float]]) -> list[tuple[int, int]]:
            \"\"\"entities: list of (entity_id, x, y, radius).
            Return sorted list of unique (min_id, max_id) pairs whose circles overlap
            (distance_sq <= (r1 + r2)^2).
            \"\"\"
            pairs = []
            n = len(entities)
            for i in range(n):
                id1, x1, y1, r1 = entities[i]
                for j in range(i + 1, n):
                    id2, x2, y2, r2 = entities[j]
                    dx = x1 - x2
                    dy = y1 - y2
                    rs = r1 + r2
                    if dx * dx + dy * dy <= rs * rs:
                        pairs.append((id1, id2) if id1 < id2 else (id2, id1))
            pairs.sort()
            return pairs
    """)

    gold_code = textwrap.dedent("""\
        import math
        from collections import defaultdict

        def find_overlapping_pairs(entities: list[tuple[int, float, float, float]]) -> list[tuple[int, int]]:
            if len(entities) < 2:
                return []
            max_r = max(e[3] for e in entities)
            cell_size = max(max_r * 2.0, 1e-6)
            inv_cell = 1.0 / cell_size

            grid: dict[tuple[int, int], list[int]] = defaultdict(list)
            for idx, (_, x, y, _) in enumerate(entities):
                cx = math.floor(x * inv_cell)
                cy = math.floor(y * inv_cell)
                grid[(cx, cy)].append(idx)

            pairs: list[tuple[int, int]] = []
            # Check within each cell and strictly 4 forward neighbor cells to avoid duplicate work
            neighbor_offsets = ((1, 0), (-1, 1), (0, 1), (1, 1))
            for (cx, cy), bucket in grid.items():
                blen = len(bucket)
                for a in range(blen):
                    i = bucket[a]
                    id1, x1, y1, r1 = entities[i]
                    for b in range(a + 1, blen):
                        j = bucket[b]
                        id2, x2, y2, r2 = entities[j]
                        dx = x1 - x2
                        dy = y1 - y2
                        rs = r1 + r2
                        if dx * dx + dy * dy <= rs * rs:
                            pairs.append((id1, id2) if id1 < id2 else (id2, id1))
                for ox, oy in neighbor_offsets:
                    other = grid.get((cx + ox, cy + oy))
                    if not other:
                        continue
                    for i in bucket:
                        id1, x1, y1, r1 = entities[i]
                        for j in other:
                            id2, x2, y2, r2 = entities[j]
                            dx = x1 - x2
                            dy = y1 - y2
                            rs = r1 + r2
                            if dx * dx + dy * dy <= rs * rs:
                                pairs.append((id1, id2) if id1 < id2 else (id2, id1))
            pairs.sort()
            return pairs
    """)

    seed_bench = rng.randint(1000, 999999)
    prompt = textwrap.dedent(f"""\
        Optimize this 2D broadphase collision detector so it returns the **exact same sorted list**
        of overlapping `(min_id, max_id)` pairs as the naive `O(N^2)` reference below, while achieving
        at least a **5x speedup** on `N={n_entities}` entities scattered in a `{world_size}x{world_size}` arena
        (radii in `[0.5, {max_radius}]`, including negative coordinates and varying radii).

        Naive baseline (too slow for 60 FPS):
        ```python
        {naive_code.strip()}
        ```

        Requirements:
        - Pure Python stdlib only (no third-party packages).
        - Exact equality with naive `dx*dx + dy*dy <= (r1 + r2)**2` (including tangent touches and negative coordinates).
        - Must be at least 5x faster than the naive baseline on `N={n_entities}` entities.

        Return a single self-contained Python code block defining `find_overlapping_pairs`.
    """)

    harness = textwrap.dedent(f"""\
        import random, time
        from solution import find_overlapping_pairs

        def naive_ref(entities):
            pairs = []
            n = len(entities)
            for i in range(n):
                id1, x1, y1, r1 = entities[i]
                for j in range(i + 1, n):
                    id2, x2, y2, r2 = entities[j]
                    dx = x1 - x2
                    dy = y1 - y2
                    rs = r1 + r2
                    if dx * dx + dy * dy <= rs * rs:
                        pairs.append((id1, id2) if id1 < id2 else (id2, id1))
            pairs.sort()
            return pairs

        rng = random.Random({seed_bench})
        # Edge test: negative coords + tangent circles + big radius vs tiny radius
        edge = [(10, -5.0, -5.0, 2.0), (2, -2.0, -5.0, 1.0), (7, -2.0, -5.0, 0.5), (99, 100.0, 100.0, 0.5)]
        assert find_overlapping_pairs(edge) == naive_ref(edge), "Edge case mismatch"

        entities = [
            (i, rng.uniform(-{world_size}/2, {world_size}/2), rng.uniform(-{world_size}/2, {world_size}/2), rng.uniform(0.5, {max_radius}))
            for i in range({n_entities})
        ]
        t0 = time.perf_counter()
        exp = naive_ref(entities)
        t_naive = time.perf_counter() - t0

        t1 = time.perf_counter()
        got = find_overlapping_pairs(entities)
        t_opt = time.perf_counter() - t1

        assert got == exp, f"Mismatch: got {{len(got)}} pairs vs exp {{len(exp)}}"
        speedup = t_naive / max(t_opt, 1e-6)
        assert speedup >= 5.0, f"Speedup {{speedup:.2f}}x < 5.0x (naive={{t_naive:.3f}}s, opt={{t_opt:.3f}}s)"
        print(f"PASS speedup={{speedup:.1f}}x pairs={{len(got)}}")
    """)

    return {
        "id": f"v3_game_perf_{idx:04d}",
        "domain": "gamedev",
        "family": "perf_spatial",
        "prompt": prompt,
        "gold_code": gold_code,
        "buggy_code": naive_code,  # naive passes correctness but FAILS >=5x speedup!
        "harness": harness,
        "license": "MIT",
        "meta": {"world_size": world_size, "n_entities": n_entities, "max_radius": max_radius},
    }


# ---------------------------------------------------------------------------
# Family 4: Long-Context Multi-File Game Mini-Repo Audit (~8K-14K tokens!)
# Directly trains DeepSeek V4.1's L24/28/32 sparse-attention indexers!
# ---------------------------------------------------------------------------

def _make_filler_subsystem(rng: random.Random, mod_name: str, seed_tag: int) -> str:
    """Generate realistic, self-contained game-engine utility code (audio/camera/telemetry/loot tables)
    so the mini-repo hits realistic multi-file scale (~8K-14K tokens) with genuine cross-references."""
    lines = [
        f'"""Subsystem `{mod_name}` — deterministic utility module (seed={seed_tag})."""',
        "from __future__ import annotations",
        "import math",
        "",
    ]
    tables = [f"{mod_name.upper()}_PRESETS_{k}" for k in range(3)]
    for t_i, tname in enumerate(tables):
        lines.append(f"{tname} = {{")
        for j in range(18):
            key = f"profile_{t_i}_{j:02d}"
            v1 = round(rng.uniform(0.1, 9.9), 3)
            v2 = rng.randint(10, 500)
            v3 = round(rng.uniform(-1.0, 1.0), 3)
            lines.append(f'    "{key}": {{"gain": {v1}, "budget": {v2}, "bias": {v3}, "tag": "{mod_name}_{j}"}},')
        lines.append("}")
        lines.append("")
    for fn_i in range(6):
        lines.extend([
            f"def compute_{mod_name}_metric_{fn_i}(values: list[float], weight: float = {round(rng.uniform(0.5, 2.5), 2)}) -> float:",
            f'    """Weighted smooth evaluation helper #{fn_i} for {mod_name}."""',
            "    if not values:",
            "        return 0.0",
            f"    acc = sum(v * (1.0 + 0.05 * (idx % 5)) for idx, v in enumerate(values))",
            "    return round((acc / len(values)) * weight, 6)",
            "",
        ])
    return "\n".join(lines) + "\n"


def gen_longctx_repo_audit_task(rng: random.Random, idx: int) -> dict[str, Any]:
    crit_mult = rng.choice([1.5, 1.75, 2.0])
    armor_k = rng.choice([50.0, 80.0, 100.0])
    max_stack = rng.choice([5, 10, 20])
    regen_interval = rng.choice([3, 4, 5])

    # 7-file mini-repo with 3 subtle cross-file bugs spanning:
    #   Bug A (combat.py <-> constants.py): Element multiplier uses wrong key + armor mitigation inverted
    #   Bug B (inventory.py <-> ecs.py): Unequipping an item forgets to remove its stat bonus when stack_count > 1 / wrong slot clear
    #   Bug C (save_load.py <-> scheduler.py): Serialization drops `next_tick` phase offset for periodic tasks!
    files_gold: dict[str, str] = {
        "constants.py": textwrap.dedent(f"""\
            \"\"\"Shared engine constants and element effectiveness matrix.\"\"\"
            CRIT_MULTIPLIER = {crit_mult}
            ARMOR_SCALE = {armor_k}
            MAX_ITEM_STACK = {max_stack}
            REGEN_INTERVAL_TICKS = {regen_interval}

            # (attacker_element, defender_element) -> damage multiplier
            ELEMENT_MATRIX = {{
                ("FIRE", "ICE"): 1.5,
                ("ICE", "LIGHTNING"): 1.5,
                ("LIGHTNING", "FIRE"): 1.5,
                ("ICE", "FIRE"): 0.75,
                ("LIGHTNING", "ICE"): 0.75,
                ("FIRE", "LIGHTNING"): 0.75,
            }}
        """),
        "ecs.py": textwrap.dedent("""\
            \"\"\"Lightweight deterministic Entity-Component registry.\"\"\"
            from __future__ import annotations
            from dataclasses import dataclass, field

            @dataclass
            class Stats:
                hp: float
                max_hp: float
                atk: float
                armor: float
                element: str = "NEUTRAL"

            @dataclass
            class Entity:
                eid: int
                name: str
                stats: Stats
                equipped: dict[str, dict] = field(default_factory=dict)
                bag: dict[str, int] = field(default_factory=dict)
                alive: bool = True

            class World:
                def __init__(self):
                    self.entities: dict[int, Entity] = {}
                    self.tick_count: int = 0

                def spawn(self, eid: int, name: str, stats: Stats) -> Entity:
                    ent = Entity(eid=eid, name=name, stats=stats)
                    self.entities[eid] = ent
                    return ent

                def get(self, eid: int) -> Entity:
                    return self.entities[eid]
        """),
        "combat.py": textwrap.dedent("""\
            \"\"\"Combat damage resolution using constants.ELEMENT_MATRIX and ARMOR_SCALE.\"\"\"
            from __future__ import annotations
            from constants import ARMOR_SCALE, CRIT_MULTIPLIER, ELEMENT_MATRIX
            from ecs import Entity

            def compute_damage(attacker: Entity, defender: Entity, is_crit: bool = False) -> float:
                if not attacker.alive or not defender.alive:
                    return 0.0
                elem_mult = ELEMENT_MATRIX.get((attacker.stats.element, defender.stats.element), 1.0)
                crit_mult = CRIT_MULTIPLIER if is_crit else 1.0
                raw = attacker.stats.atk * elem_mult * crit_mult
                # Standard hyperbolic armor mitigation: scale / (scale + max(0, armor))
                mitigation = ARMOR_SCALE / (ARMOR_SCALE + max(0.0, defender.stats.armor))
                return round(raw * mitigation, 4)

            def apply_attack(attacker: Entity, defender: Entity, is_crit: bool = False) -> float:
                dmg = compute_damage(attacker, defender, is_crit=is_crit)
                defender.stats.hp = round(max(0.0, defender.stats.hp - dmg), 4)
                if defender.stats.hp <= 0.0:
                    defender.alive = False
                return dmg
        """),
        "inventory.py": textwrap.dedent("""\
            \"\"\"Inventory stacking & equipment stat-modifier management.\"\"\"
            from __future__ import annotations
            from constants import MAX_ITEM_STACK
            from ecs import Entity

            def add_item(ent: Entity, item_id: str, qty: int) -> int:
                \"\"\"Add up to MAX_ITEM_STACK items; return overflow quantity not added.\"\"\"
                cur = ent.bag.get(item_id, 0)
                room = max(0, MAX_ITEM_STACK - cur)
                added = min(qty, room)
                ent.bag[item_id] = cur + added
                return qty - added

            def equip_item(ent: Entity, slot: str, item: dict) -> dict | None:
                \"\"\"Equip item dict (`{id, atk_bonus, armor_bonus}`), swapping out any existing item in `slot`.\"\"\"
                prev = unequip_item(ent, slot)
                ent.equipped[slot] = dict(item)
                ent.stats.atk += float(item.get("atk_bonus", 0.0))
                ent.stats.armor += float(item.get("armor_bonus", 0.0))
                return prev

            def unequip_item(ent: Entity, slot: str) -> dict | None:
                prev = ent.equipped.pop(slot, None)
                if prev is not None:
                    ent.stats.atk -= float(prev.get("atk_bonus", 0.0))
                    ent.stats.armor -= float(prev.get("armor_bonus", 0.0))
                return prev
        """),
        "scheduler.py": textwrap.dedent("""\
            \"\"\"Deterministic periodic tick scheduler for regen / status timers.\"\"\"
            from __future__ import annotations
            from dataclasses import dataclass

            @dataclass
            class ScheduledTask:
                task_id: str
                target_eid: int
                interval: int
                next_tick: int
                amount: float

            class Scheduler:
                def __init__(self):
                    self.tasks: list[ScheduledTask] = []

                def schedule(self, task: ScheduledTask) -> None:
                    self.tasks.append(task)

                def step(self, world) -> list[tuple[str, int, float]]:
                    world.tick_count += 1
                    fired = []
                    for t in self.tasks:
                        if world.tick_count >= t.next_tick:
                            ent = world.entities.get(t.target_eid)
                            if ent and ent.alive:
                                old_hp = ent.stats.hp
                                ent.stats.hp = round(min(ent.stats.max_hp, ent.stats.hp + t.amount), 4)
                                fired.append((t.task_id, t.target_eid, round(ent.stats.hp - old_hp, 4)))
                            t.next_tick += t.interval
                    return fired
        """),
        "save_load.py": textwrap.dedent("""\
            \"\"\"Deterministic JSON save/load snapshot preserving world + scheduler state.\"\"\"
            from __future__ import annotations
            import json
            from ecs import Entity, Stats, World
            from scheduler import ScheduledTask, Scheduler

            def save_state(world: World, sched: Scheduler) -> str:
                payload = {
                    "tick_count": world.tick_count,
                    "entities": [
                        {
                            "eid": e.eid,
                            "name": e.name,
                            "alive": e.alive,
                            "stats": {
                                "hp": e.stats.hp,
                                "max_hp": e.stats.max_hp,
                                "atk": e.stats.atk,
                                "armor": e.stats.armor,
                                "element": e.stats.element,
                            },
                            "equipped": e.equipped,
                            "bag": e.bag,
                        }
                        for e in sorted(world.entities.values(), key=lambda x: x.eid)
                    ],
                    "tasks": [
                        {
                            "task_id": t.task_id,
                            "target_eid": t.target_eid,
                            "interval": t.interval,
                            "next_tick": t.next_tick,
                            "amount": t.amount,
                        }
                        for t in sched.tasks
                    ],
                }
                return json.dumps(payload, sort_keys=True)

            def load_state(blob: str) -> tuple[World, Scheduler]:
                data = json.loads(blob)
                world = World()
                world.tick_count = int(data["tick_count"])
                for ed in data["entities"]:
                    st = Stats(**ed["stats"])
                    ent = world.spawn(ed["eid"], ed["name"], st)
                    ent.alive = bool(ed["alive"])
                    ent.equipped = {k: dict(v) for k, v in ed["equipped"].items()}
                    ent.bag = dict(ed["bag"])
                sched = Scheduler()
                for td in data["tasks"]:
                    sched.schedule(ScheduledTask(**td))
                return world, sched
        """),
        "audio_telemetry.py": _make_filler_subsystem(rng, "audio_telemetry", idx * 10 + 1),
        "camera_rig.py": _make_filler_subsystem(rng, "camera_rig", idx * 10 + 2),
        "loot_tables.py": _make_filler_subsystem(rng, "loot_tables", idx * 10 + 3),
    }

    # Inject 3 subtle cross-file bugs into combat.py, inventory.py, save_load.py!
    files_buggy = dict(files_gold)
    files_buggy["combat.py"] = textwrap.dedent("""\
        \"\"\"Combat damage resolution using constants.ELEMENT_MATRIX and ARMOR_SCALE.\"\"\"
        from __future__ import annotations
        from constants import ARMOR_SCALE, CRIT_MULTIPLIER, ELEMENT_MATRIX
        from ecs import Entity

        def compute_damage(attacker: Entity, defender: Entity, is_crit: bool = False) -> float:
            if not attacker.alive or not defender.alive:
                return 0.0
            # Bug 1: reversed element lookup tuple (defender, attacker)
            elem_mult = ELEMENT_MATRIX.get((defender.stats.element, attacker.stats.element), 1.0)
            crit_mult = CRIT_MULTIPLIER if is_crit else 1.0
            raw = attacker.stats.atk * elem_mult * crit_mult
            # Bug 2: wrong armor formula (divides by armor instead of scale + armor)
            mitigation = max(0.0, 1.0 - defender.stats.armor / ARMOR_SCALE)
            return round(raw * mitigation, 4)

        def apply_attack(attacker: Entity, defender: Entity, is_crit: bool = False) -> float:
            dmg = compute_damage(attacker, defender, is_crit=is_crit)
            defender.stats.hp = round(max(0.0, defender.stats.hp - dmg), 4)
            if defender.stats.hp <= 0.0:
                defender.alive = False
            return dmg
    """)
    files_buggy["inventory.py"] = textwrap.dedent("""\
        \"\"\"Inventory stacking & equipment stat-modifier management.\"\"\"
        from __future__ import annotations
        from constants import MAX_ITEM_STACK
        from ecs import Entity

        def add_item(ent: Entity, item_id: str, qty: int) -> int:
            cur = ent.bag.get(item_id, 0)
            ent.bag[item_id] = cur + qty  # Bug: ignores MAX_ITEM_STACK cap!
            return 0

        def equip_item(ent: Entity, slot: str, item: dict) -> dict | None:
            # Bug: overwrites slot without subtracting previous item's atk/armor bonus!
            prev = ent.equipped.get(slot)
            ent.equipped[slot] = dict(item)
            ent.stats.atk += float(item.get("atk_bonus", 0.0))
            ent.stats.armor += float(item.get("armor_bonus", 0.0))
            return prev

        def unequip_item(ent: Entity, slot: str) -> dict | None:
            prev = ent.equipped.pop(slot, None)
            if prev is not None:
                ent.stats.atk -= float(prev.get("atk_bonus", 0.0))
                ent.stats.armor -= float(prev.get("armor_bonus", 0.0))
            return prev
    """)
    files_buggy["save_load.py"] = textwrap.dedent("""\
        \"\"\"Deterministic JSON save/load snapshot preserving world + scheduler state.\"\"\"
        from __future__ import annotations
        import json
        from ecs import Entity, Stats, World
        from scheduler import ScheduledTask, Scheduler

        def save_state(world: World, sched: Scheduler) -> str:
            payload = {
                "tick_count": world.tick_count,
                "entities": [
                    {
                        "eid": e.eid,
                        "name": e.name,
                        "alive": e.alive,
                        "stats": {
                            "hp": e.stats.hp,
                            "max_hp": e.stats.max_hp,
                            "atk": e.stats.atk,
                            "armor": e.stats.armor,
                            "element": e.stats.element,
                        },
                        "equipped": e.equipped,
                        "bag": e.bag,
                    }
                    for e in sorted(world.entities.values(), key=lambda x: x.eid)
                ],
                "tasks": [
                    {
                        "task_id": t.task_id,
                        "target_eid": t.target_eid,
                        "interval": t.interval,
                        "amount": t.amount,
                    }
                    for t in sched.tasks
                ],
            }
            return json.dumps(payload, sort_keys=True)

        def load_state(blob: str) -> tuple[World, Scheduler]:
            data = json.loads(blob)
            world = World()
            world.tick_count = int(data["tick_count"])
            for ed in data["entities"]:
                st = Stats(**ed["stats"])
                ent = world.spawn(ed["eid"], ed["name"], st)
                ent.alive = bool(ed["alive"])
                ent.equipped = {k: dict(v) for k, v in ed["equipped"].items()}
                ent.bag = dict(ed["bag"])
            sched = Scheduler()
            for td in data["tasks"]:
                # Bug: resets next_tick to tick_count + interval instead of preserving saved next_tick!
                sched.schedule(ScheduledTask(
                    task_id=td["task_id"],
                    target_eid=td["target_eid"],
                    interval=td["interval"],
                    next_tick=world.tick_count + td["interval"],
                    amount=td["amount"],
                ))
            return world, sched
    """)

    # Build full prompt containing all 9 files (~8K-12K tokens)
    repo_dump = "\n\n".join(
        f"### {fname}\n```python\n{content.strip()}\n```"
        for fname, content in files_buggy.items()
    )
    prompt = textwrap.dedent(f"""\
        Below is a 9-file Python game mini-repository. Three modules (`combat.py`, `inventory.py`,
        and `save_load.py`) contain subtle cross-file bugs that violate the engine contracts defined
        in `constants.py`, `ecs.py`, and `scheduler.py`:

        1. `combat.py`:
           - `ELEMENT_MATRIX` is keyed `(attacker_element, defender_element)`.
           - Armor mitigation MUST be hyperbolic: `ARMOR_SCALE / (ARMOR_SCALE + max(0.0, defender.stats.armor))`
             (so high armor approaches 0 asymptotically instead of going to 0 or negative!).
        2. `inventory.py`:
           - `add_item` must enforce `constants.MAX_ITEM_STACK` per item ID and return the overflow quantity not added.
           - `equip_item` must cleanly unequip any previously equipped item in the same `slot` (removing its old `atk_bonus`/`armor_bonus`) before applying the new item's bonuses, and return the previous item (or `None`).
        3. `save_load.py`:
           - Round-tripping `(world, sched)` through `save_state` -> `load_state` MUST preserve exact `next_tick` phase offsets for every `ScheduledTask` so ticking after reload produces identical results to an uninterrupted run!

        Repository files:
        {repo_dump}

        Return ONLY the repaired versions of the 3 modified files (`combat.py`, `inventory.py`, `save_load.py`),
        each clearly headed with `### <filename>` followed by a fenced ```python code block.
    """)

    harness = textwrap.dedent(f"""\
        import math
        from constants import ARMOR_SCALE, CRIT_MULTIPLIER, MAX_ITEM_STACK, REGEN_INTERVAL_TICKS
        from ecs import Stats, World
        from combat import apply_attack, compute_damage
        from inventory import add_item, equip_item, unequip_item
        from scheduler import ScheduledTask, Scheduler
        from save_load import load_state, save_state

        w = World()
        hero = w.spawn(1, "Pyro", Stats(hp=100.0, max_hp=120.0, atk=30.0, armor=20.0, element="FIRE"))
        boss = w.spawn(2, "Cryo", Stats(hp=200.0, max_hp=200.0, atk=25.0, armor=120.0, element="ICE"))

        # 1. Inventory stack cap + equip swap stat integrity
        ov1 = add_item(hero, "potion", MAX_ITEM_STACK + 4)
        assert ov1 == 4 and hero.bag["potion"] == MAX_ITEM_STACK, f"stack cap broken: ov={{ov1}} bag={{hero.bag}}"
        equip_item(hero, "weapon", {{"id": "sword1", "atk_bonus": 10.0, "armor_bonus": 2.0}})
        assert math.isclose(hero.stats.atk, 40.0) and math.isclose(hero.stats.armor, 22.0)
        prev = equip_item(hero, "weapon", {{"id": "sword2", "atk_bonus": 15.0, "armor_bonus": 0.0}})
        assert prev["id"] == "sword1"
        assert math.isclose(hero.stats.atk, 45.0), f"atk leaked: {{hero.stats.atk}}"
        assert math.isclose(hero.stats.armor, 20.0), f"armor leaked: {{hero.stats.armor}}"

        # 2. Combat element direction + hyperbolic armor mitigation (boss armor > ARMOR_SCALE!)
        expected_dmg = round(45.0 * 1.5 * CRIT_MULTIPLIER * (ARMOR_SCALE / (ARMOR_SCALE + 120.0)), 4)
        dmg = apply_attack(hero, boss, is_crit=True)
        assert math.isclose(dmg, expected_dmg, abs_tol=1e-4), f"combat dmg={{dmg}} exp={{expected_dmg}}"

        # 3. Scheduler + Save/Load round-trip equivalence
        w_ref = World()
        h_ref = w_ref.spawn(1, "Pyro", Stats(hp=60.0, max_hp=120.0, atk=45.0, armor=20.0, element="FIRE"))
        s_ref = Scheduler()
        s_ref.schedule(ScheduledTask("regen", 1, REGEN_INTERVAL_TICKS, REGEN_INTERVAL_TICKS, 12.5))

        w_sl = World()
        h_sl = w_sl.spawn(1, "Pyro", Stats(hp=60.0, max_hp=120.0, atk=45.0, armor=20.0, element="FIRE"))
        s_sl = Scheduler()
        s_sl.schedule(ScheduledTask("regen", 1, REGEN_INTERVAL_TICKS, REGEN_INTERVAL_TICKS, 12.5))

        # Run 2 ticks (mid-phase!), save & reload w_sl, then run 8 more ticks and compare!
        ref_log = []
        sl_log = []
        for _ in range(2):
            ref_log.append(s_ref.step(w_ref))
            sl_log.append(s_sl.step(w_sl))
        blob = save_state(w_sl, s_sl)
        w_sl, s_sl = load_state(blob)
        for _ in range(8):
            ref_log.append(s_ref.step(w_ref))
            sl_log.append(s_sl.step(w_sl))

        assert sl_log == ref_log, f"Save/load desynced scheduler!\\nsl={{sl_log}}\\nref={{ref_log}}"
        assert math.isclose(w_sl.get(1).stats.hp, w_ref.get(1).stats.hp, abs_tol=1e-4)
        print("PASS")
    """)

    gold_response = "\n\n".join(
        f"### {fname}\n```python\n{files_gold[fname].strip()}\n```"
        for fname in ("combat.py", "inventory.py", "save_load.py")
    )
    buggy_response = "\n\n".join(
        f"### {fname}\n```python\n{files_buggy[fname].strip()}\n```"
        for fname in ("combat.py", "inventory.py", "save_load.py")
    )

    return {
        "id": f"v3_game_longctx_{idx:04d}",
        "domain": "gamedev",
        "family": "longctx_repo_audit",
        "prompt": prompt,
        "base_files": files_buggy,
        "gold_response": gold_response,
        "buggy_response": buggy_response,
        "harness": harness,
        "license": "MIT",
        "meta": {
            "num_files": len(files_buggy),
            "approx_prompt_chars": len(prompt),
            "approx_prompt_tokens": len(prompt) // 4,
        },
    }


def verify_gamedev_task(task: dict[str, Any], response: str) -> tuple[bool, str]:
    if task["family"] == "longctx_repo_audit":
        patched = extract_named_files(response)
        if not patched:
            return False, "no_named_python_files_found"
        merged = dict(task["base_files"])
        merged.update(patched)
        return run_python_harness(merged, task["harness"])
    code = extract_python_code(response)
    if not code:
        return False, "no_python_code_block"
    return run_python_harness({"solution.py": code}, task["harness"])


def generate_batch(count_core: int = 90, count_longctx: int = 30, seed: int = 20260303) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    core_gens = [gen_gameloop_audit_task, gen_math_physics_ai_task, gen_perf_spatial_task]
    core = [core_gens[i % len(core_gens)](rng, i) for i in range(count_core)]
    longctx = [gen_longctx_repo_audit_task(rng, i) for i in range(count_longctx)]
    return core, longctx


def self_test() -> None:
    core, longctx = generate_batch(count_core=6, count_longctx=2, seed=202)
    for item in core:
        ok, msg = verify_gamedev_task(item, f"```python\n{item['gold_code']}\n```")
        assert ok, f"Gold failed on {item['id']}: {msg}"
        ok_bad, msg_bad = verify_gamedev_task(item, f"```python\n{item['buggy_code']}\n```")
        assert not ok_bad, f"Buggy starter unexpectedly passed on {item['id']} ({msg_bad})"
    for item in longctx:
        ok, msg = verify_gamedev_task(item, item["gold_response"])
        assert ok, f"Long-ctx gold failed on {item['id']}: {msg}"
        ok_bad, _ = verify_gamedev_task(item, item["buggy_response"])
        assert not ok_bad, f"Long-ctx buggy unexpectedly passed on {item['id']}"
    tok_est = longctx[0]["meta"]["approx_prompt_tokens"]
    print(f"[gen_gamedev] PASS ({len(core)} core + {len(longctx)} longctx [~{tok_est} tok/prompt]: gold PASS, buggy FAIL)")


if __name__ == "__main__":
    self_test()
