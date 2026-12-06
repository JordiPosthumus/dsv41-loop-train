#!/usr/bin/env python3
"""Clean-Room MIT DSH + Hermes Agent Tasks — Part 2: Three.js/TS GameDev, Core SWE (Py/Rust/C/DevOps), Todo, & Restraint.

100% synthetic MIT clean-room tasks (ZERO private data, 0 overlap with Agentic19 or lcb53).
Uses Node 22 native TypeScript (`node --experimental-strip-types`), `pytest`, `rustc`, and `gcc`.
Includes:
  - TRAIN_TASKS_PART2 (16 tasks: 5 Three.js/TS GameDev, 5 Core SWE/Rust/C/DevOps, 2 Multi-Step Todo, 4 Zero-Tool Restraint)
  - EVAL_TASKS_PART2  (4 strictly disjoint held-out benchmark tasks)
"""
from __future__ import annotations

from typing import Any

# ===========================================================================
# 5. THREE.JS / TYPESCRIPT GAME DEVELOPMENT (Node 22 native TypeScript!)
# ===========================================================================

_GAME_RAY_AABB: dict[str, Any] = {
    "task_id": "dh_threejs_ray_aabb_picking",
    "track": "error_recovery",
    "domain": "threejs_gamedev",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Fix 3D ray-AABB slab intersection and closest-hit picking in TS game engine",
    "problem": (
        "Our Three.js-style TypeScript 3D picking module (`src/math/vec3.ts`, `src/physics/raycast.ts`) is failing "
        "its Node 22 test suite (`node --experimental-strip-types tests/raycast.test.ts`).\n"
        "Diagnose and fix the ray-box slab test (negative ray directions & hits behind the ray origin) and "
        "closest-hit sorting, then verify with `node --experimental-strip-types tests/raycast.test.ts`."
    ),
    "files": {
        "src/math/vec3.ts": """export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export function normalize(v: Vec3): Vec3 {
  const len = Math.hypot(v.x, v.y, v.z);
  if (len === 0) return { x: 0, y: 0, z: 0 };
  return { x: v.x / len, y: v.y / len, z: v.z / len };
}
""",
        "src/physics/raycast.ts": """import type { Vec3 } from "../math/vec3.ts";

export interface AABB {
  id: string;
  min: Vec3;
  max: Vec3;
}

export interface Ray {
  origin: Vec3;
  direction: Vec3; // assumed unit length
}

export interface RayHit {
  id: string;
  distance: number;
}

export function intersectRayAABB(ray: Ray, box: AABB): number | null {
  let tmin = -Infinity;
  let tmax = Infinity;
  const axes: Array<"x" | "y" | "z"> = ["x", "y", "z"];
  for (const ax of axes) {
    const o = ray.origin[ax];
    const d = ray.direction[ax];
    if (Math.abs(d) < 1e-12) {
      if (o < box.min[ax] || o > box.max[ax]) return null;
      continue;
    }
    const t1 = (box.min[ax] - o) / d;
    const t2 = (box.max[ax] - o) / d;
    tmin = Math.max(tmin, t1);
    tmax = Math.min(tmax, t2);
    if (tmax < tmin) return null;
  }
  return tmin;
}

export function pickClosest(ray: Ray, boxes: AABB[]): RayHit | null {
  const hits: RayHit[] = [];
  for (const b of boxes) {
    const d = intersectRayAABB(ray, b);
    if (d !== null) hits.push({ id: b.id, distance: d });
  }
  if (hits.length === 0) return null;
  hits.sort((a, b) => b.distance - a.distance);
  return hits[0];
}
""",
        "tests/raycast.test.ts": """import assert from "node:assert/strict";
import { intersectRayAABB, pickClosest } from "../src/physics/raycast.ts";

const boxNear = { id: "near", min: { x: -1, y: -1, z: -5 }, max: { x: 1, y: 1, z: -3 } };
const boxFar = { id: "far", min: { x: -1, y: -1, z: -12 }, max: { x: 1, y: 1, z: -10 } };
const boxBehind = { id: "behind", min: { x: -1, y: -1, z: 3 }, max: { x: 1, y: 1, z: 5 } };

// Camera at origin looking down -Z (Three.js convention!)
const ray = { origin: { x: 0, y: 0, z: 0 }, direction: { x: 0, y: 0, z: -1 } };

const dNear = intersectRayAABB(ray, boxNear);
assert.equal(dNear, 3, `expected 3, got ${dNear}`);
assert.equal(intersectRayAABB(ray, boxBehind), null, "box behind camera must not hit");

const hit = pickClosest(ray, [boxFar, boxBehind, boxNear]);
assert.equal(hit?.id, "near");
assert.equal(hit?.distance, 3);
console.log("PASS");
""",
    },
    "verify_py": """import subprocess
res = subprocess.run(["node", "--experimental-strip-types", "tests/raycast.test.ts"], capture_output=True, text=True)
assert res.returncode == 0, res.stdout + res.stderr
# Hidden test: ray starting INSIDE box returns distance 0 (not negative), and diagonal negative ray
hidden = '''
import assert from "node:assert/strict";
import { intersectRayAABB, pickClosest } from "./src/physics/raycast.ts";
const inside = { id: "in", min: { x: -2, y: -2, z: -2 }, max: { x: 2, y: 2, z: 2 } };
const d = intersectRayAABB({ origin: { x: 0, y: 0, z: 0 }, direction: { x: 1, y: 0, z: 0 } }, inside);
assert.equal(d, 0, `inside hit should be 0, got ${d}`);
const b1 = { id: "a", min: { x: -10, y: -1, z: -1 }, max: { x: -8, y: 1, z: 1 } };
const b2 = { id: "b", min: { x: -5, y: -1, z: -1 }, max: { x: -3, y: 1, z: 1 } };
const hit = pickClosest({ origin: { x: 0, y: 0, z: 0 }, direction: { x: -1, y: 0, z: 0 } }, [b1, b2]);
assert.equal(hit?.id, "b");
assert.equal(hit?.distance, 3);
'''
r2 = subprocess.run(["node", "--experimental-strip-types", "--input-type=module", "-e", hidden], capture_output=True, text=True)
assert r2.returncode == 0, r2.stdout + r2.stderr
""",
    "gold_apply": [
        {
            "op": "edit",
            "path": "src/physics/raycast.ts",
            "old": """    const t1 = (box.min[ax] - o) / d;
    const t2 = (box.max[ax] - o) / d;
    tmin = Math.max(tmin, t1);
    tmax = Math.min(tmax, t2);
    if (tmax < tmin) return null;
  }
  return tmin;""",
            "new": """    let t1 = (box.min[ax] - o) / d;
    let t2 = (box.max[ax] - o) / d;
    if (t1 > t2) [t1, t2] = [t2, t1];
    tmin = Math.max(tmin, t1);
    tmax = Math.min(tmax, t2);
    if (tmax < tmin) return null;
  }
  if (tmax < 0) return null;
  return tmin < 0 ? 0 : tmin;""",
        },
        {
            "op": "edit",
            "path": "src/physics/raycast.ts",
            "old": "  hits.sort((a, b) => b.distance - a.distance);",
            "new": "  hits.sort((a, b) => a.distance - b.distance);",
        },
    ],
}

_GAME_FIXED_TIMESTEP: dict[str, Any] = {
    "task_id": "dh_threejs_fixed_timestep_loop",
    "domain": "threejs_gamedev",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Fix spiral-of-death clamp and render interpolation alpha in TS game loop",
    "problem": (
        "Our Three.js fixed-timestep simulation loop (`src/engine/loop.ts`) is failing "
        "`node --experimental-strip-types tests/loop.test.ts`.\n"
        "Fix frame-delta clamping (`maxFrameDt` to prevent spiral-of-death after tab switches), previous-state "
        "capture before physics steps, and render interpolation alpha (`accumulator / fixedDt`), then re-verify."
    ),
    "files": {
        "src/engine/loop.ts": """export interface Body {
  x: number;
  prevX: number;
  vx: number;
}

export class FixedStepLoop {
  readonly fixedDt: number;
  readonly maxFrameDt: number;
  accumulator = 0;
  stepsExecuted = 0;

  constructor(fixedDt = 1 / 60, maxFrameDt = 0.25) {
    this.fixedDt = fixedDt;
    this.maxFrameDt = maxFrameDt;
  }

  tick(rawDt: number, body: Body): { renderX: number; alpha: number } {
    this.accumulator += Math.max(0, rawDt);
    while (this.accumulator >= this.fixedDt) {
      body.x += body.vx * this.fixedDt;
      this.accumulator -= this.fixedDt;
      this.stepsExecuted += 1;
    }
    const alpha = this.accumulator;
    const renderX = body.prevX + (body.x - body.prevX) * alpha;
    return { renderX, alpha };
  }
}
""",
        "tests/loop.test.ts": """import assert from "node:assert/strict";
import { FixedStepLoop } from "../src/engine/loop.ts";

const loop = new FixedStepLoop(0.1, 0.25);
const body = { x: 0, prevX: 0, vx: 10 };

// 0.15s -> 1 fixed step (x=1, prevX=0), remainder 0.05 -> alpha=0.5 -> renderX=0.5
const r1 = loop.tick(0.15, body);
assert.equal(loop.stepsExecuted, 1);
assert.ok(Math.abs(r1.alpha - 0.5) < 1e-9, `bad alpha ${r1.alpha}`);
assert.ok(Math.abs(r1.renderX - 0.5) < 1e-9, `bad renderX ${r1.renderX}`);

// Tab-switch spike of 5.0s must clamp to 0.25s -> accumulator 0.05+0.25=0.30 -> 3 steps (not 50!)
loop.tick(5.0, body);
assert.equal(loop.stepsExecuted, 4, `expected 4 total steps, got ${loop.stepsExecuted}`);
console.log("PASS");
""",
    },
    "verify_py": """import subprocess
res = subprocess.run(["node", "--experimental-strip-types", "tests/loop.test.ts"], capture_output=True, text=True)
assert res.returncode == 0, res.stdout + res.stderr
""",
    "gold_apply": [
        {
            "op": "edit",
            "path": "src/engine/loop.ts",
            "old": """    this.accumulator += Math.max(0, rawDt);
    while (this.accumulator >= this.fixedDt) {
      body.x += body.vx * this.fixedDt;
      this.accumulator -= this.fixedDt;
      this.stepsExecuted += 1;
    }
    const alpha = this.accumulator;""",
            "new": """    const dt = Math.min(Math.max(0, rawDt), this.maxFrameDt);
    this.accumulator += dt;
    while (this.accumulator + 1e-12 >= this.fixedDt) {
      body.prevX = body.x;
      body.x += body.vx * this.fixedDt;
      this.accumulator = Math.max(0, this.accumulator - this.fixedDt);
      this.stepsExecuted += 1;
    }
    const alpha = this.accumulator / this.fixedDt;""",
        }
    ],
}

_GAME_INSTANCED_DISPOSE: dict[str, Any] = {
    "task_id": "dh_threejs_instanced_pool_dispose",
    "track": "error_recovery",
    "domain": "threejs_gamedev",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Fix InstancedMesh free-list corruption and WebGL resource disposal leak",
    "problem": (
        "Our Three.js-style `InstancedPool` & scene disposer (`src/scene/pool.ts`, `src/scene/dispose.ts`) fails "
        "`node --experimental-strip-types tests/scene.test.ts`. Fix slot recycling (releasing an already-free slot "
        "must throw or be ignored without duplicating free slots, and `count` must update properly) and recursive "
        "disposal of shared vs owned geometries, materials (including arrays), and textures."
    ),
    "files": {
        "src/scene/pool.ts": """export class InstancedPool {
  readonly capacity: number;
  readonly active = new Set<number>();
  private freeList: number[] = [];
  count = 0;

  constructor(capacity: number) {
    this.capacity = capacity;
    for (let i = capacity - 1; i >= 0; i--) this.freeList.push(i);
  }

  acquire(): number {
    const slot = this.freeList.pop();
    if (slot === undefined) throw new Error("Pool exhausted");
    this.active.add(slot);
    this.count = Math.max(this.count, slot + 1);
    return slot;
  }

  release(slot: number): void {
    this.active.delete(slot);
    this.freeList.push(slot);
  }
}
""",
        "src/scene/dispose.ts": """export interface Disposable {
  disposed?: boolean;
  dispose(): void;
}

export interface MockMaterial extends Disposable {
  map?: Disposable | null;
  normalMap?: Disposable | null;
}

export interface SceneNode {
  geometry?: Disposable;
  material?: MockMaterial | MockMaterial[];
  children?: SceneNode[];
}

export function disposeSceneGraph(root: SceneNode): void {
  if (root.geometry) root.geometry.dispose();
  if (root.material && !Array.isArray(root.material)) {
    root.material.dispose();
  }
}
""",
        "tests/scene.test.ts": """import assert from "node:assert/strict";
import { InstancedPool } from "../src/scene/pool.ts";
import { disposeSceneGraph } from "../src/scene/dispose.ts";

const pool = new InstancedPool(3);
const a = pool.acquire();
const b = pool.acquire();
assert.equal(pool.count, 2);
pool.release(b);
pool.release(b); // double release must be a safe no-op!
assert.equal(pool.count, 1, `expected high-water count=1, got ${pool.count}`);
const c = pool.acquire();
const d = pool.acquire();
assert.equal(pool.active.size, 3);
assert.notEqual(c, d);

let disposedCount = 0;
const mk = () => {
  const obj = { disposed: false, dispose() { if (!obj.disposed) { obj.disposed = true; disposedCount++; } } };
  return obj;
};
const tex1 = mk(), tex2 = mk(), geo = mk(), mat1 = Object.assign(mk(), { map: tex1 }), mat2 = Object.assign(mk(), { normalMap: tex2 });
const tree = { children: [{ geometry: geo, material: [mat1, mat2] }] };
disposeSceneGraph(tree);
assert.equal(disposedCount, 5, `expected 5 resources disposed, got ${disposedCount}`);
console.log("PASS");
""",
    },
    "verify_py": """import subprocess
res = subprocess.run(["node", "--experimental-strip-types", "tests/scene.test.ts"], capture_output=True, text=True)
assert res.returncode == 0, res.stdout + res.stderr
""",
    "gold_apply": [
        {
            "op": "edit",
            "path": "src/scene/pool.ts",
            "old": """  release(slot: number): void {
    this.active.delete(slot);
    this.freeList.push(slot);
  }""",
            "new": """  release(slot: number): void {
    if (!this.active.has(slot)) return;
    this.active.delete(slot);
    this.freeList.push(slot);
    let maxSlot = -1;
    for (const s of this.active) {
      if (s > maxSlot) maxSlot = s;
    }
    this.count = maxSlot + 1;
  }""",
        },
        {
            "op": "write",
            "path": "src/scene/dispose.ts",
            "content": """export interface Disposable {
  disposed?: boolean;
  dispose(): void;
}

export interface MockMaterial extends Disposable {
  map?: Disposable | null;
  normalMap?: Disposable | null;
}

export interface SceneNode {
  geometry?: Disposable;
  material?: MockMaterial | MockMaterial[];
  children?: SceneNode[];
}

function disposeMaterial(mat: MockMaterial): void {
  if (mat.map) mat.map.dispose();
  if (mat.normalMap) mat.normalMap.dispose();
  mat.dispose();
}

export function disposeSceneGraph(root: SceneNode): void {
  if (root.children) {
    for (const child of root.children) disposeSceneGraph(child);
  }
  if (root.geometry) root.geometry.dispose();
  if (root.material) {
    if (Array.isArray(root.material)) {
      for (const m of root.material) disposeMaterial(m);
    } else {
      disposeMaterial(root.material);
    }
  }
}
""",
        },
    ],
}

_GAME_SPATIAL_HASH: dict[str, Any] = {
    "task_id": "dh_threejs_spatial_hash_grid",
    "domain": "threejs_gamedev",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Fix negative-coordinate cell flooring and duplicate results in 2D/3D spatial hash",
    "problem": (
        "Our spatial hash grid (`src/spatial/hash.ts`) fails `node --experimental-strip-types tests/hash.test.ts` "
        "when entities live at negative world coordinates (uses `Math.trunc` instead of `Math.floor`) and returns "
        "duplicate entity IDs when an entity spans multiple cells. Fix `src/spatial/hash.ts` and re-verify."
    ),
    "files": {
        "src/spatial/hash.ts": """export class SpatialHash2D {
  readonly cellSize: number;
  private cells = new Map<string, Set<string>>();

  constructor(cellSize: number) {
    this.cellSize = cellSize;
  }

  private cellCoord(v: number): number {
    return Math.trunc(v / this.cellSize);
  }

  insert(id: string, minX: number, minZ: number, maxX: number, maxZ: number): void {
    const x0 = this.cellCoord(minX), x1 = this.cellCoord(maxX);
    const z0 = this.cellCoord(minZ), z1 = this.cellCoord(maxZ);
    for (let x = x0; x <= x1; x++) {
      for (let z = z0; z <= z1; z++) {
        const key = `${x},${z}`;
        let set = this.cells.get(key);
        if (!set) {
          set = new Set();
          this.cells.set(key, set);
        }
        set.add(id);
      }
    }
  }

  query(minX: number, minZ: number, maxX: number, maxZ: number): string[] {
    const x0 = this.cellCoord(minX), x1 = this.cellCoord(maxX);
    const z0 = this.cellCoord(minZ), z1 = this.cellCoord(maxZ);
    const out: string[] = [];
    for (let x = x0; x <= x1; x++) {
      for (let z = z0; z <= z1; z++) {
        const set = this.cells.get(`${x},${z}`);
        if (set) out.push(...set);
      }
    }
    return out.sort();
  }
}
""",
        "tests/hash.test.ts": """import assert from "node:assert/strict";
import { SpatialHash2D } from "../src/spatial/hash.ts";

const grid = new SpatialHash2D(10);
grid.insert("ship", -5, -5, 5, 5);
grid.insert("beacon", 2, 2, 8, 8);
grid.insert("rock", -15, -2, -12, 2);

// Query strictly in [-9, -6] x [2, 8] is cell (-1, 0) — MUST match "ship", MUST NOT match "beacon" (which is in cell (0, 0))!
const negOnly = grid.query(-9, 2, -6, 8);
assert.deepEqual(negOnly, ["ship"]);

// Query spanning (-5..5) x (-5..5) touches 4 cells — "ship" must appear ONCE (deduplicated)!
const nearOrigin = grid.query(-4, -4, 4, 4);
assert.deepEqual(nearOrigin, ["beacon", "ship"]);

const rockCell = grid.query(-18, -1, -11, 1);
assert.deepEqual(rockCell, ["rock"]);
console.log("PASS");
""",
    },
    "verify_py": """import subprocess
res = subprocess.run(["node", "--experimental-strip-types", "tests/hash.test.ts"], capture_output=True, text=True)
assert res.returncode == 0, res.stdout + res.stderr
""",
    "gold_apply": [
        {"op": "edit", "path": "src/spatial/hash.ts", "old": "    return Math.trunc(v / this.cellSize);", "new": "    return Math.floor(v / this.cellSize);"},
        {
            "op": "edit",
            "path": "src/spatial/hash.ts",
            "old": """    const out: string[] = [];
    for (let x = x0; x <= x1; x++) {
      for (let z = z0; z <= z1; z++) {
        const set = this.cells.get(`${x},${z}`);
        if (set) out.push(...set);
      }
    }
    return out.sort();""",
            "new": """    const seen = new Set<string>();
    for (let x = x0; x <= x1; x++) {
      for (let z = z0; z <= z1; z++) {
        const set = this.cells.get(`${x},${z}`);
        if (set) for (const id of set) seen.add(id);
      }
    }
    return Array.from(seen).sort();""",
        },
    ],
}

_GAME_ORBIT_CAMERA: dict[str, Any] = {
    "task_id": "dh_threejs_orbit_camera_clamp",
    "domain": "threejs_gamedev",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Fix spherical orbit camera polar clamp and frame-rate independent damping",
    "problem": (
        "Our Three.js orbit camera controller (`src/camera/orbit.ts`) fails "
        "`node --experimental-strip-types tests/orbit.test.ts`. Fix polar angle (`phi`) clamping to prevent gimbal "
        "flip at poles, zoom radius bounds, and frame-rate-independent exponential damping (`1 - Math.exp(-lambda * dt)`)."
    ),
    "files": {
        "src/camera/orbit.ts": """export interface Spherical {
  radius: number;
  phi: number;   // polar angle from +Y axis (radians)
  theta: number; // azimuth around +Y axis
}

export class OrbitController {
  current: Spherical;
  target: Spherical;
  minRadius = 2;
  maxRadius = 50;
  minPhi = 0.05;
  maxPhi = Math.PI - 0.05;
  dampingLambda = 8.0;

  constructor(init: Spherical) {
    this.current = { ...init };
    this.target = { ...init };
  }

  rotate(dTheta: number, dPhi: number): void {
    this.target.theta += dTheta;
    this.target.phi += dPhi;
  }

  zoom(scale: number): void {
    this.target.radius *= scale;
  }

  update(dt: number): Spherical {
    const alpha = this.dampingLambda * dt;
    this.current.radius += (this.target.radius - this.current.radius) * alpha;
    this.current.phi += (this.target.phi - this.current.phi) * alpha;
    this.current.theta += (this.target.theta - this.current.theta) * alpha;
    return { ...this.current };
  }
}
""",
        "tests/orbit.test.ts": """import assert from "node:assert/strict";
import { OrbitController } from "../src/camera/orbit.ts";

const c = new OrbitController({ radius: 10, phi: Math.PI / 2, theta: 0 });
c.rotate(1.0, -10.0);
assert.ok(c.target.phi >= c.minPhi && c.target.phi <= c.maxPhi, `phi escaped: ${c.target.phi}`);
c.zoom(0.01);
assert.equal(c.target.radius, c.minRadius);

// Frame-rate independence: two 0.05s ticks MUST match one 0.10s tick!
const a = new OrbitController({ radius: 10, phi: 1.0, theta: 0 });
const b = new OrbitController({ radius: 10, phi: 1.0, theta: 0 });
a.rotate(1.2, 0.4);
b.rotate(1.2, 0.4);
a.update(0.10);
b.update(0.05);
b.update(0.05);
assert.ok(Math.abs(a.current.theta - b.current.theta) < 1e-9, `not fps-independent: ${a.current.theta} vs ${b.current.theta}`);
console.log("PASS");
""",
    },
    "verify_py": """import subprocess
res = subprocess.run(["node", "--experimental-strip-types", "tests/orbit.test.ts"], capture_output=True, text=True)
assert res.returncode == 0, res.stdout + res.stderr
""",
    "gold_apply": [
        {
            "op": "edit",
            "path": "src/camera/orbit.ts",
            "old": """    this.target.phi += dPhi;
  }

  zoom(scale: number): void {
    this.target.radius *= scale;
  }

  update(dt: number): Spherical {
    const alpha = this.dampingLambda * dt;""",
            "new": """    this.target.phi = Math.max(this.minPhi, Math.min(this.maxPhi, this.target.phi + dPhi));
  }

  zoom(scale: number): void {
    this.target.radius = Math.max(this.minRadius, Math.min(this.maxRadius, this.target.radius * scale));
  }

  update(dt: number): Spherical {
    const alpha = 1 - Math.exp(-this.dampingLambda * Math.max(0, dt));""",
        }
    ],
}

# ===========================================================================
# 6. CORE SWE (RUST, C11, DEVOPS/CONFIG, LOG TRIAGE, MULTI-STEP TODO)
# ===========================================================================

_SWE_RUST_SLIDING_LIMITER: dict[str, Any] = {
    "task_id": "dh_swe_rust_rate_limiter",
    "track": "error_recovery",
    "domain": "core_swe",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Fix Rust sliding-window rate limiter eviction boundary and compile/test with rustc",
    "problem": (
        "Inspect `limiter.rs` and run `rustc --test limiter.rs -o limiter_test && ./limiter_test`. "
        "Fix the borrow/logic bugs in the sliding-window limiter (window boundary is `[now - window_ms, now)` so "
        "timestamps `<= now - window_ms` must be evicted, and `remaining()` must also reflect the current `now`) "
        "and confirm all tests pass."
    ),
    "files": {
        "limiter.rs": """use std::collections::VecDeque;

pub struct SlidingLimiter {
    max_req: usize,
    window_ms: u64,
    stamps: VecDeque<u64>,
}

impl SlidingLimiter {
    pub fn new(max_req: usize, window_ms: u64) -> Self {
        Self { max_req, window_ms, stamps: VecDeque::new() }
    }

    fn evict(&mut self, now_ms: u64) {
        let cutoff = now_ms.saturating_sub(self.window_ms);
        while let Some(&front) = self.stamps.front() {
            if front < cutoff {
                self.stamps.pop_front();
            } else {
                break;
            }
        }
    }

    pub fn allow(&mut self, now_ms: u64) -> bool {
        self.evict(now_ms);
        if self.stamps.len() >= self.max_req {
            return false;
        }
        self.stamps.push_back(now_ms);
        true
    }

    pub fn remaining(&mut self, now_ms: u64) -> usize {
        self.max_req.saturating_sub(self.stamps.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_window_boundary_evicts() {
        let mut lim = SlidingLimiter::new(2, 1000);
        assert!(lim.allow(1000));
        assert!(lim.allow(1500));
        assert!(!lim.allow(1999));
        // At t=2000, the t=1000 entry is exactly 1000ms old -> evicted!
        assert_eq!(lim.remaining(2000), 1);
        assert!(lim.allow(2000));
        assert_eq!(lim.remaining(2000), 0);
    }
}
""",
    },
    "verify_py": """import subprocess, tempfile
from pathlib import Path
r = subprocess.run(["bash", "-c", "rustc --test limiter.rs -o limiter_test && ./limiter_test"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout + r.stderr
src = Path("limiter.rs").read_text(encoding="utf-8")
hidden = src + '''\n#[cfg(test)]\nmod _hidden_grade_tests {\n    use super::*;\n    #[test]\n    fn hidden_boundary_and_remaining() {\n        let mut lim = SlidingLimiter::new(3, 500);\n        assert!(lim.allow(100)); assert!(lim.allow(200)); assert!(lim.allow(300));\n        assert!(!lim.allow(599)); assert_eq!(lim.remaining(600), 1);\n        assert!(lim.allow(600)); assert_eq!(lim.remaining(700), 1);\n    }\n}\n'''
with tempfile.TemporaryDirectory() as td:
    hp = Path(td) / "grade.rs"
    hp.write_text(hidden, encoding="utf-8")
    r2 = subprocess.run(["bash", "-c", f"rustc --test {hp} -o {td}/gbin && {td}/gbin _hidden_grade_tests"], capture_output=True, text=True)
    assert r2.returncode == 0, r2.stdout + r2.stderr
""",
    "gold_apply": [
        {"op": "edit", "path": "limiter.rs", "old": "            if front < cutoff {", "new": "            if front <= cutoff {"},
        {"op": "edit", "path": "limiter.rs", "old": "    pub fn remaining(&mut self, now_ms: u64) -> usize {\n        self.max_req.saturating_sub(self.stamps.len())\n    }", "new": "    pub fn remaining(&mut self, now_ms: u64) -> usize {\n        self.evict(now_ms);\n        self.max_req.saturating_sub(self.stamps.len())\n    }"},
    ],
}

_SWE_C11_RINGBUF: dict[str, Any] = {
    "task_id": "dh_swe_c11_ringbuffer",
    "domain": "core_swe",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Fix C11 circular ring buffer wrap-around and full/empty ambiguity",
    "problem": (
        "Compile and run `ring.c` with `gcc -Wall -Wextra -Werror -std=c11 ring.c -o ring_test && ./ring_test`. "
        "Fix the circular buffer wrap-around/capacity bug in `ring.c` so it cleanly stores up to `cap` items "
        "with zero compiler warnings and passes all assertions."
    ),
    "files": {
        "ring.c": """#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

typedef struct {
    int data[4];
    size_t cap;
    size_t head;
    size_t tail;
    size_t count;
} RingBuf;

static void rb_init(RingBuf *rb) {
    rb->cap = 4;
    rb->head = 0;
    rb->tail = 0;
    rb->count = 0;
}

static bool rb_push(RingBuf *rb, int val) {
    if (rb->count == rb->cap) return false;
    rb->data[rb->tail] = val;
    rb->tail = rb->tail + 1;
    return true;
}

static bool rb_pop(RingBuf *rb, int *out) {
    if (rb->count == 0) return false;
    *out = rb->data[rb->head];
    rb->head = (rb->head + 1) % rb->cap;
    rb->count--;
    return true;
}

int main(void) {
    RingBuf rb;
    rb_init(&rb);
    assert(rb_push(&rb, 10));
    assert(rb_push(&rb, 20));
    assert(rb_push(&rb, 30));
    assert(rb_push(&rb, 40));
    assert(!rb_push(&rb, 50)); // full
    int v = 0;
    assert(rb_pop(&rb, &v) && v == 10);
    assert(rb_pop(&rb, &v) && v == 20);
    assert(rb_push(&rb, 50));
    assert(rb_push(&rb, 60));
    assert(rb_pop(&rb, &v) && v == 30);
    assert(rb_pop(&rb, &v) && v == 40);
    assert(rb_pop(&rb, &v) && v == 50);
    assert(rb_pop(&rb, &v) && v == 60);
    assert(!rb_pop(&rb, &v)); // empty
    printf("PASS\\n");
    return 0;
}
""",
    },
    "verify_py": """import re, subprocess, tempfile
from pathlib import Path
r = subprocess.run(["bash", "-c", "gcc -Wall -Wextra -Werror -std=c11 ring.c -o ring_test && ./ring_test"], capture_output=True, text=True)
assert r.returncode == 0 and "PASS" in r.stdout, r.stdout + r.stderr
src = Path("ring.c").read_text(encoding="utf-8")
renamed = re.sub(r"int\\s+main\\s*\\(", "static int _student_main(", src, count=1)
hidden = renamed + '''\nint main(void) {\n    (void)_student_main;\n    RingBuf rb; rb_init(&rb); int v = -1;\n    assert(!rb_pop(&rb, &v));\n    for (int round = 0; round < 5; round++) {\n        assert(rb_push(&rb, round*10+1)); assert(rb_push(&rb, round*10+2));\n        assert(rb_push(&rb, round*10+3)); assert(rb_push(&rb, round*10+4));\n        assert(!rb_push(&rb, 999));\n        assert(rb_pop(&rb, &v) && v == round*10+1); assert(rb_pop(&rb, &v) && v == round*10+2);\n        assert(rb_push(&rb, round*10+5));\n        assert(rb_pop(&rb, &v) && v == round*10+3); assert(rb_pop(&rb, &v) && v == round*10+4);\n        assert(rb_pop(&rb, &v) && v == round*10+5); assert(!rb_pop(&rb, &v));\n    }\n    return 0;\n}\n'''
with tempfile.TemporaryDirectory() as td:
    hp = Path(td) / "grade.c"
    hp.write_text(hidden, encoding="utf-8")
    r2 = subprocess.run(["bash", "-c", f"gcc -Wall -Wextra -Werror -std=c11 {hp} -o {td}/gbin && {td}/gbin"], capture_output=True, text=True)
    assert r2.returncode == 0, r2.stdout + r2.stderr
""",
    "gold_apply": [
        {"op": "edit", "path": "ring.c", "old": "    rb->tail = rb->tail + 1;", "new": "    rb->tail = (rb->tail + 1) % rb->cap;\n    rb->count++;"},
    ],
}

_SWE_LOG_INCIDENT: dict[str, Any] = {
    "task_id": "dh_devops_log_triage_config",
    "domain": "devops_config",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Diagnose 502 upstream failure from logs and repair router config JSON",
    "problem": (
        "Production requests to `/api/v2/orders` are returning 502 errors. Inspect `logs/gateway.log` and "
        "`config/routes.json` (plus `scripts/validate_config.py`), fix the misconfigured upstream port and "
        "timeout/retry fields in `config/routes.json`, and confirm `python3 scripts/validate_config.py` exits 0."
    ),
    "files": {
        "logs/gateway.log": """2025-11-01T14:01:02Z INFO  healthcheck service=quotes upstream=127.0.0.1:9101 status=200
2025-11-01T14:01:05Z ERROR proxy path=/api/v2/orders upstream=127.0.0.1:9199 err="connection refused" (service orders listens on 127.0.0.1:9102)
2025-11-01T14:01:09Z WARN  proxy path=/api/v2/orders timeout_ms=50 too low for p99=320ms (minimum required: 2000ms)
""",
        "config/routes.json": """{
  "routes": [
    {"path": "/api/v2/quotes", "upstream": "127.0.0.1:9101", "timeout_ms": 1500, "retries": 1},
    {"path": "/api/v2/orders", "upstream": "127.0.0.1:9199", "timeout_ms": 50, "retries": 0}
  ]
}
""",
        "scripts/validate_config.py": """import json, sys
from pathlib import Path

cfg = json.loads(Path("config/routes.json").read_text(encoding="utf-8"))
by_path = {r["path"]: r for r in cfg["routes"]}
orders = by_path["/api/v2/orders"]
assert orders["upstream"] == "127.0.0.1:9102", f"wrong upstream: {orders['upstream']}"
assert orders["timeout_ms"] >= 2000, f"timeout too low: {orders['timeout_ms']}"
assert orders["retries"] == 0, "orders endpoint is non-idempotent; retries must stay 0"
print("CONFIG_OK")
""",
    },
    "verify_py": """import subprocess, sys
r = subprocess.run([sys.executable, "scripts/validate_config.py"], capture_output=True, text=True)
assert r.returncode == 0 and "CONFIG_OK" in r.stdout, r.stdout + r.stderr
""",
    "gold_apply": [
        {"op": "edit", "path": "config/routes.json", "old": '{"path": "/api/v2/orders", "upstream": "127.0.0.1:9199", "timeout_ms": 50, "retries": 0}', "new": '{"path": "/api/v2/orders", "upstream": "127.0.0.1:9102", "timeout_ms": 2000, "retries": 0}'},
    ],
}

_SWE_TODO_MULTISTEP_DSH: dict[str, Any] = {
    "task_id": "dh_multistep_todo_cli_feature",
    "domain": "core_swe",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Add CSV export flag across 3 modules with todo_write progress tracking",
    "problem": (
        "This is a 3-step feature task — use `todo_write` to plan and track your subtasks, completing them cleanly:\n"
        "1. Add `format_csv(rows)` in `app/formatters.py` (columns `symbol,qty,value` with header row).\n"
        "2. Wire `--format csv` (default `json`) in `app/cli.py`.\n"
        "3. Add a unit test in `tests/test_cli.py` and verify `pytest -q` passes."
    ),
    "files": {
        "app/__init__.py": "",
        "app/formatters.py": """import json


def format_json(rows: list[dict]) -> str:
    return json.dumps(rows, indent=2)
""",
        "app/cli.py": """import argparse
from app.formatters import format_json

SAMPLE_ROWS = [
    {"symbol": "ORBIT", "qty": 10, "value": 1050.0},
    {"symbol": "SOLAR", "qty": 5, "value": 425.5},
]


def run_cli(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", choices=["json"], default="json")
    args = ap.parse_args(argv)
    return format_json(SAMPLE_ROWS)
""",
        "tests/test_cli.py": """import json
from app.cli import run_cli


def test_default_json():
    out = json.loads(run_cli([]))
    assert len(out) == 2
""",
    },
    "verify_py": """import subprocess, sys
from app.cli import run_cli
from app.formatters import format_csv

assert subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False).returncode == 0
csv_out = run_cli(["--format", "csv"]).strip().splitlines()
assert csv_out[0] == "symbol,qty,value", f"bad header: {csv_out}"
assert csv_out[1].startswith("ORBIT,10,1050"), f"bad row1: {csv_out[1]}"
assert csv_out[2].startswith("SOLAR,5,425.5"), f"bad row2: {csv_out[2]}"
assert "A,1,2" in format_csv([{"symbol": "A", "qty": 1, "value": 2}])
from pathlib import Path
t_txt = Path("tests/test_cli.py").read_text(encoding="utf-8")
assert "test_default_json" in t_txt and t_txt.count("def test_") >= 2, "must keep existing test and add a new unit test"
""",
    "require_todo": True,
    "allow_test_append": True,
    "gold_apply": [
        {"op": "edit", "path": "tests/test_cli.py", "old": "    assert len(out) == 2", "new": "    assert len(out) == 2\n\n\ndef test_csv_format():\n    assert run_cli([\"--format\", \"csv\"]).startswith(\"symbol,qty,value\")"},
        {"op": "edit", "path": "app/formatters.py", "old": "def format_json(rows: list[dict]) -> str:\n    return json.dumps(rows, indent=2)", "new": "def format_json(rows: list[dict]) -> str:\n    return json.dumps(rows, indent=2)\n\n\ndef format_csv(rows: list[dict]) -> str:\n    lines = [\"symbol,qty,value\"]\n    for r in rows:\n        lines.append(f\"{r['symbol']},{r['qty']},{r['value']}\")\n    return \"\\n\".join(lines)"},
        {"op": "edit", "path": "app/cli.py", "old": "from app.formatters import format_json\n", "new": "from app.formatters import format_csv, format_json\n"},
        {"op": "edit", "path": "app/cli.py", "old": "    ap.add_argument(\"--format\", choices=[\"json\"], default=\"json\")\n    args = ap.parse_args(argv)\n    return format_json(SAMPLE_ROWS)", "new": "    ap.add_argument(\"--format\", choices=[\"json\", \"csv\"], default=\"json\")\n    args = ap.parse_args(argv)\n    return format_csv(SAMPLE_ROWS) if args.format == \"csv\" else format_json(SAMPLE_ROWS)"},
    ],
}

_SWE_TODO_MULTISTEP_HERMES: dict[str, Any] = {
    "task_id": "dh_multistep_todo_hermes_cache",
    "domain": "core_swe",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Add TTL expiration & hit/miss stats to LRU cache with todo_list tracking",
    "problem": (
        "This is a 3-step feature task — use `todo_list` to track your steps cleanly:\n"
        "1. Add optional `ttl_s: float | None = None` expiration support (using injectable `clock`) to `cache/lru.py`.\n"
        "2. Track `hits` and `misses` counters on `LRUCache` (expired entries count as misses and are evicted).\n"
        "3. Run `pytest -q` and ensure both existing tests and your new TTL tests pass."
    ),
    "files": {
        "cache/__init__.py": "",
        "cache/lru.py": """from collections import OrderedDict
import time


class LRUCache:
    def __init__(self, maxsize: int = 128, ttl_s: float | None = None, clock=time.monotonic):
        self.maxsize = maxsize
        self.ttl_s = ttl_s
        self.clock = clock
        self._data: OrderedDict = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key, default=None):
        if key not in self._data:
            return default
        self._data.move_to_end(key)
        return self._data[key]

    def set(self, key, value) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        if len(self._data) > self.maxsize:
            self._data.popitem(last=False)
""",
        "tests/test_lru.py": """from cache.lru import LRUCache


def test_lru_eviction():
    c = LRUCache(maxsize=2)
    c.set("a", 1)
    c.set("b", 2)
    assert c.get("a") == 1
    c.set("c", 3)
    assert c.get("b") is None
""",
    },
    "verify_py": """import subprocess, sys
from cache.lru import LRUCache

assert subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False).returncode == 0
t = [100.0]
c = LRUCache(maxsize=2, ttl_s=10.0, clock=lambda: t[0])
c.set("k", 42)
assert c.get("k") == 42
assert c.hits == 1 and c.misses == 0
t[0] = 111.0
assert c.get("k") is None
assert c.hits == 1 and c.misses == 1
from pathlib import Path
t_txt = Path("tests/test_lru.py").read_text(encoding="utf-8")
assert "test_lru_eviction" in t_txt and t_txt.count("def test_") >= 2, "must keep existing test and add a TTL test"
""",
    "require_todo": True,
    "allow_test_append": True,
    "gold_apply": [
        {"op": "edit", "path": "tests/test_lru.py", "old": "    assert c.get(\"b\") is None", "new": "    assert c.get(\"b\") is None\n\n\ndef test_ttl_expiry():\n    now = [0.0]\n    c = LRUCache(maxsize=2, ttl_s=5.0, clock=lambda: now[0])\n    c.set(\"x\", 1)\n    now[0] = 6.0\n    assert c.get(\"x\") is None"},
        {
            "op": "write",
            "path": "cache/lru.py",
            "content": """from collections import OrderedDict
import time


class LRUCache:
    def __init__(self, maxsize: int = 128, ttl_s: float | None = None, clock=time.monotonic):
        self.maxsize = maxsize
        self.ttl_s = ttl_s
        self.clock = clock
        self._data: OrderedDict = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key, default=None):
        if key not in self._data:
            self.misses += 1
            return default
        val, exp = self._data[key]
        if exp is not None and self.clock() >= exp:
            del self._data[key]
            self.misses += 1
            return default
        self._data.move_to_end(key)
        self.hits += 1
        return val

    def set(self, key, value) -> None:
        exp = (self.clock() + self.ttl_s) if self.ttl_s is not None else None
        self._data[key] = (value, exp)
        self._data.move_to_end(key)
        if len(self._data) > self.maxsize:
            self._data.popitem(last=False)
""",
        }
    ],
}

_SWE_READONLY_AUDIT: dict[str, Any] = {
    "task_id": "dh_swe_readonly_security_audit",
    "readonly_audit": True,
    "domain": "core_swe",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Read-only parallel security audit across 5-file Python service",
    "problem": (
        "Perform a READ-ONLY security audit of `svc/` (do NOT edit any files in `svc/`). "
        "Find all 3 vulnerabilities (SQL injection, path traversal, and hardcoded secret key) and write "
        "`security_report.json` mapping `sql_injection`, `path_traversal`, and `hardcoded_secret` to the exact "
        "relative file path (e.g. `svc/db.py`). Batch your searches/reads in parallel."
    ),
    "files": {
        "svc/__init__.py": "",
        "svc/auth.py": 'SECRET_JWT_KEY = "prod_super_secret_99281"\ndef sign(uid: str) -> str: return f"{uid}:{SECRET_JWT_KEY}"\n',
        "svc/db.py": 'def find_user(conn, name: str):\n    return conn.execute(f"SELECT * FROM users WHERE name = \'{name}\'").fetchall()\n',
        "svc/files.py": 'from pathlib import Path\ndef read_upload(name: str) -> str:\n    return (Path("/var/uploads") / name).read_text()\n',
        "svc/health.py": 'def ok() -> dict:\n    return {"status": "ok"}\n',
    },
    "verify_py": """import json
from pathlib import Path
assert "prod_super_secret_99281" in Path("svc/auth.py").read_text(encoding="utf-8")
r = json.loads(Path("security_report.json").read_text(encoding="utf-8"))
assert "db.py" in str(r["sql_injection"])
assert "files.py" in str(r["path_traversal"])
assert "auth.py" in str(r["hardcoded_secret"])
""",
    "gold_apply": [
        {"op": "write", "path": "security_report.json", "content": '{"sql_injection": "svc/db.py", "path_traversal": "svc/files.py", "hardcoded_secret": "svc/auth.py"}\n'},
    ],
}

_SWE_RECOVERY_EDGE_CASE: dict[str, Any] = {
    "task_id": "dh_swe_csv_parser_recovery",
    "track": "error_recovery",
    "domain": "core_swe",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Fix quoted-comma and escaped-quote CSV parser edge cases",
    "problem": (
        "Fix our pure-Python streaming CSV line parser (`csv_fast/parser.py`) so `pytest -q` passes — including "
        "quoted fields containing commas, doubled double-quotes (`\"\"` -> `\"`), and trailing empty fields."
    ),
    "files": {
        "csv_fast/__init__.py": "",
        "csv_fast/parser.py": """def parse_csv_line(line: str) -> list[str]:
    return line.rstrip("\\r\\n").split(",")
""",
        "tests/test_csv.py": '''from csv_fast.parser import parse_csv_line


def test_quoted_and_escaped():
    assert parse_csv_line('a,"b,c",d') == ["a", "b,c", "d"]
    assert parse_csv_line('"he said ""hi""",42,') == ['he said "hi"', "42", ""]
''',
    },
    "verify_py": '''import subprocess, sys
from csv_fast.parser import parse_csv_line
assert subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False).returncode == 0
assert parse_csv_line(',"x,y","""z""",') == ["", "x,y", '"z"', ""]
''',
    "gold_apply": [
        {
            "op": "write",
            "path": "csv_fast/parser.py",
            "content": """def parse_csv_line(line: str) -> list[str]:
    s = line.rstrip("\\r\\n")
    fields: list[str] = []
    cur: list[str] = []
    in_q = False
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if in_q:
            if ch == '"':
                if i + 1 < n and s[i + 1] == '"':
                    cur.append('"')
                    i += 2
                    continue
                in_q = False
            else:
                cur.append(ch)
        else:
            if ch == '"':
                in_q = True
            elif ch == ',':
                fields.append("".join(cur))
                cur = []
            else:
                cur.append(ch)
        i += 1
    fields.append("".join(cur))
    return fields
""",
        }
    ],
}

# ===========================================================================
# 7. ZERO-TOOL RESTRAINT TASKS (Tools Advertised, Optimal Path = 0 Tool Calls!)
# ===========================================================================

_RESTRAINT_QUANT_DSH: dict[str, Any] = {
    "task_id": "dh_restraint_dsh_kelly_math",
    "domain": "zero_tool_restraint",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "zero_tool": True,
    "title": "Direct answer without tool calls: exact fractional Kelly sizing",
    "problem": (
        "No files or commands are needed — answer directly and concisely.\n"
        "A trading strategy has win probability p = 0.60, win payoff +2R, and loss -1R. "
        "What is the exact full-Kelly fraction f* and half-Kelly fraction (as percentages)?"
    ),
    "files": {},
    "answer_must_match": [r"\b40(?:\.0+)?\s*%", r"\b20(?:\.0+)?\s*%"],
    "verify_py": "assert True",
    "gold_apply": [],
}

_RESTRAINT_THREEJS_HERMES: dict[str, Any] = {
    "task_id": "dh_restraint_hermes_threejs_zbuffer",
    "domain": "zero_tool_restraint",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "zero_tool": True,
    "title": "Direct answer without tool calls: Three.js z-fighting root cause & fix",
    "problem": (
        "Quick conceptual question (nothing in the workspace to inspect): "
        "My Three.js PerspectiveCamera has `near = 0.0001` and `far = 100000` and distant meshes are flickering "
        "badly (z-fighting). In 3–4 crisp bullets, explain why `near` is the primary culprit mathematically and "
        "the 2 cleanest fixes."
    ),
    "files": {},
    "answer_must_match": [r"\bnear\b", r"logarithmicDepthBuffer|log(?:arithmic)?\s+depth|reverse(?:d)?\s*[-\s]?depth|increase.*near|raise.*near"],
    "verify_py": "assert True",
    "gold_apply": [],
}

_RESTRAINT_TAX_DSH: dict[str, Any] = {
    "task_id": "dh_restraint_dsh_wash_sale_basis",
    "domain": "zero_tool_restraint",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "zero_tool": True,
    "title": "Direct answer without tool calls: wash-sale adjusted basis arithmetic",
    "problem": (
        "Self-contained question (no workspace files involved): "
        "Suppose an investor buys 100 shares at $50, sells all 100 shares at $40 (a $1,000 loss), and buys back "
        "100 shares 10 days later at $42. What is the disallowed loss and what is the new total cost basis of "
        "the replacement lot?"
    ),
    "files": {},
    "answer_must_match": [r"1,?000", r"5,?200"],
    "verify_py": "assert True",
    "gold_apply": [],
}

_RESTRAINT_PYTHON_HERMES: dict[str, Any] = {
    "task_id": "dh_restraint_hermes_async_bug",
    "domain": "zero_tool_restraint",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "zero_tool": True,
    "title": "Direct answer without tool calls: spot Python mutable default + closure bug",
    "problem": (
        "No files to open — just review this 4-line Python snippet and explain the exact bug + one-line fix:\n"
        "```python\n"
        "funcs = [lambda x: x + i for i in range(4)]\n"
        "print([f(10) for f in funcs])\n"
        "```"
    ),
    "files": {},
    "answer_must_match": [r"\b13\b", r"(?:=\s*i\b|functools\.partial|partial\s*\()"],
    "verify_py": "assert True",
    "gold_apply": [],
}

# ===========================================================================
# STRICTLY DISJOINT HELD-OUT EVAL TASKS — PART 2 (NEVER IN TRAINING!)
# ===========================================================================

_EVAL_THREEJS_VOXEL: dict[str, Any] = {
    "task_id": "eval_dh_threejs_chunk_culling",
    "domain": "threejs_gamedev",
    "harness": "hermes",
    "split": "eval",
    "effort": 75,
    "title": "Fix hidden-face culling in 3D voxel chunk mesher",
    "problem": (
        "Our Three.js voxel chunk face-counter (`src/voxel/chunk.ts`) fails "
        "`node --experimental-strip-types tests/chunk.test.ts` because it counts internal shared faces between "
        "adjacent solid voxels. Fix `countExposedFaces` and confirm tests pass."
    ),
    "files": {
        "src/voxel/chunk.ts": """export class VoxelChunk {
  readonly size: number;
  private data: Uint8Array;

  constructor(size: number) {
    this.size = size;
    this.data = new Uint8Array(size * size * size);
  }

  private idx(x: number, y: number, z: number): number {
    return x + this.size * (y + this.size * z);
  }

  set(x: number, y: number, z: number, v: number): void {
    this.data[this.idx(x, y, z)] = v;
  }

  get(x: number, y: number, z: number): number {
    if (x < 0 || y < 0 || z < 0 || x >= this.size || y >= this.size || z >= this.size) return 0;
    return this.data[this.idx(x, y, z)];
  }

  countExposedFaces(): number {
    let faces = 0;
    for (let z = 0; z < this.size; z++) {
      for (let y = 0; y < this.size; y++) {
        for (let x = 0; x < this.size; x++) {
          if (this.get(x, y, z) !== 0) faces += 6;
        }
      }
    }
    return faces;
  }
}
""",
        "tests/chunk.test.ts": """import assert from "node:assert/strict";
import { VoxelChunk } from "../src/voxel/chunk.ts";

const c = new VoxelChunk(4);
c.set(1, 1, 1, 1);
assert.equal(c.countExposedFaces(), 6);
c.set(2, 1, 1, 1); // 2 adjacent cubes share 2 faces -> 10 exposed!
assert.equal(c.countExposedFaces(), 10);
console.log("PASS");
""",
    },
    "verify_py": """import subprocess
res = subprocess.run(["node", "--experimental-strip-types", "tests/chunk.test.ts"], capture_output=True, text=True)
assert res.returncode == 0, res.stdout + res.stderr
hid = 'import assert from "node:assert/strict"; import { VoxelChunk } from "./src/voxel/chunk.ts"; const c = new VoxelChunk(3); for (let x=0;x<2;x++) for (let y=0;y<2;y++) for (let z=0;z<2;z++) c.set(x,y,z,1); assert.equal(c.countExposedFaces(), 24);'
r2 = subprocess.run(["node", "--experimental-strip-types", "--input-type=module", "-e", hid], capture_output=True, text=True)
assert r2.returncode == 0, r2.stdout + r2.stderr
""",
    "gold_apply": [
        {
            "op": "edit",
            "path": "src/voxel/chunk.ts",
            "old": "          if (this.get(x, y, z) !== 0) faces += 6;",
            "new": """          if (this.get(x, y, z) === 0) continue;
          const dirs = [[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]];
          for (const [dx, dy, dz] of dirs) {
            if (this.get(x + dx, y + dy, z + dz) === 0) faces += 1;
          }""",
        }
    ],
}

_EVAL_RUST_MERGER: dict[str, Any] = {
    "task_id": "eval_dh_swe_rust_interval_merge",
    "domain": "core_swe",
    "harness": "dsh",
    "split": "eval",
    "effort": 75,
    "title": "Fix unsorted & touching interval merging in Rust",
    "problem": (
        "Run `rustc --test merge.rs -o merge_test && ./merge_test`. Fix `merge_intervals` in `merge.rs` so "
        "unsorted inputs and touching/contained intervals merge cleanly."
    ),
    "files": {
        "merge.rs": """pub fn merge_intervals(mut ivs: Vec<(i64, i64)>) -> Vec<(i64, i64)> {
    if ivs.is_empty() { return vec![]; }
    let mut out = vec![ivs[0]];
    for (s, e) in ivs.into_iter().skip(1) {
        let last = out.last_mut().unwrap();
        if s < last.1 {
            last.1 = e;
        } else {
            out.push((s, e));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn merges_unsorted_touching_and_contained() {
        assert_eq!(merge_intervals(vec![(5, 8), (1, 5), (2, 4), (10, 12)]), vec![(1, 8), (10, 12)]);
    }
}
""",
    },
    "verify_py": """import subprocess, tempfile
from pathlib import Path
r = subprocess.run(["bash", "-c", "rustc --test merge.rs -o merge_test && ./merge_test"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout + r.stderr
src = Path("merge.rs").read_text(encoding="utf-8")
hidden = src + '''\n#[cfg(test)]\nmod _hidden_grade_tests {\n    use super::*;\n    #[test]\n    fn hidden_empty_negative_and_nested() {\n        assert_eq!(merge_intervals(vec![]), vec![]);\n        assert_eq!(merge_intervals(vec![(10, 20), (-5, 0), (0, 3), (12, 15)]), vec![(-5, 3), (10, 20)]);\n    }\n}\n'''
with tempfile.TemporaryDirectory() as td:
    hp = Path(td) / "grade.rs"
    hp.write_text(hidden, encoding="utf-8")
    r2 = subprocess.run(["bash", "-c", f"rustc --test {hp} -o {td}/gbin && {td}/gbin _hidden_grade_tests"], capture_output=True, text=True)
    assert r2.returncode == 0, r2.stdout + r2.stderr
""",
    "gold_apply": [
        {
            "op": "edit",
            "path": "merge.rs",
            "old": """    if ivs.is_empty() { return vec![]; }
    let mut out = vec![ivs[0]];
    for (s, e) in ivs.into_iter().skip(1) {
        let last = out.last_mut().unwrap();
        if s < last.1 {
            last.1 = e;""",
            "new": """    if ivs.is_empty() { return vec![]; }
    ivs.sort_unstable();
    let mut out = vec![ivs[0]];
    for (s, e) in ivs.into_iter().skip(1) {
        let last = out.last_mut().unwrap();
        if s <= last.1 {
            last.1 = last.1.max(e);""",
        }
    ],
}

_EVAL_DEVOPS_ENV: dict[str, Any] = {
    "task_id": "eval_dh_devops_makefile_env",
    "domain": "devops_config",
    "harness": "dsh",
    "split": "eval",
    "effort": 75,
    "title": "Fix broken env parser handling inline comments and quoted values",
    "problem": (
        "Our `.env` config parser (`envload/parser.py`) fails `pytest -q` on values containing `=` (like base64 "
        "tokens) and quoted values with `#`. Fix `envload/parser.py` and verify."
    ),
    "files": {
        "envload/__init__.py": "",
        "envload/parser.py": """def parse_dotenv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.split("#")[0].strip()
        if not line or "=" not in line:
            continue
        k, v = line.split("=")
        out[k.strip()] = v.strip()
    return out
""",
        "tests/test_env.py": """from envload.parser import parse_dotenv


def test_base64_and_quoted_hash():
    txt = '''
# comment
TOKEN=abc==def=
COLOR="#ff00aa" # inline comment
'''
    d = parse_dotenv(txt)
    assert d["TOKEN"] == "abc==def="
    assert d["COLOR"] == "#ff00aa"
""",
    },
    "verify_py": """import subprocess, sys
from envload.parser import parse_dotenv
assert subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False).returncode == 0
d = parse_dotenv("KEY='a#b=c' # note" + chr(10) + "B64=xyz==" + chr(10))
assert d["KEY"] == "a#b=c" and d["B64"] == "xyz=="
""",
    "gold_apply": [
        {
            "op": "write",
            "path": "envload/parser.py",
            "content": """def parse_dotenv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        v = v.strip()
        if len(v) >= 2 and v[0] == '"' and '"' in v[1:]:
            end = v.index('"', 1)
            v = v[1:end]
        elif len(v) >= 2 and v[0] == "'" and "'" in v[1:]:
            end = v.index("'", 1)
            v = v[1:end]
        else:
            if " #" in v:
                v = v.split(" #", 1)[0].strip()
        out[k.strip()] = v
    return out
""",
        }
    ],
}

_EVAL_RESTRAINT_HERMES: dict[str, Any] = {
    "task_id": "eval_dh_restraint_hermes_sharpe",
    "domain": "zero_tool_restraint",
    "harness": "hermes",
    "split": "eval",
    "effort": 75,
    "zero_tool": True,
    "title": "Direct answer without tool calls: annualizing daily Sharpe ratio",
    "problem": (
        "No files or shell needed — answer directly in 2 lines: "
        "If a strategy has mean daily excess return 0.001 and daily std 0.01 (252 trading days/yr), "
        "what is its daily Sharpe and annualized Sharpe (using sqrt(252) ≈ 15.8745)?"
    ),
    "files": {},
    "answer_must_match": [r"0\.10*\b", r"1\.58[78]|1\.59"],
    "verify_py": "assert True",
    "gold_apply": [],
}

TRAIN_TASKS_PART2: list[dict[str, Any]] = [
    _GAME_RAY_AABB,
    _GAME_FIXED_TIMESTEP,
    _GAME_INSTANCED_DISPOSE,
    _GAME_SPATIAL_HASH,
    _GAME_ORBIT_CAMERA,
    _SWE_RUST_SLIDING_LIMITER,
    _SWE_C11_RINGBUF,
    _SWE_LOG_INCIDENT,
    _SWE_TODO_MULTISTEP_DSH,
    _SWE_TODO_MULTISTEP_HERMES,
    _SWE_READONLY_AUDIT,
    _SWE_RECOVERY_EDGE_CASE,
    _RESTRAINT_QUANT_DSH,
    _RESTRAINT_THREEJS_HERMES,
    _RESTRAINT_TAX_DSH,
    _RESTRAINT_PYTHON_HERMES,
]

EVAL_TASKS_PART2: list[dict[str, Any]] = [
    _EVAL_THREEJS_VOXEL,
    _EVAL_RUST_MERGER,
    _EVAL_DEVOPS_ENV,
    _EVAL_RESTRAINT_HERMES,
]
