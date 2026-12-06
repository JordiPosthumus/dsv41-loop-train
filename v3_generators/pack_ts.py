"""MIT v3 TypeScript Systems & Reactive Pack (10 unique tasks, executed natively on Node v22).

License: MIT.
"""
from __future__ import annotations

from typing import Any


def _ts_prompt(title: str, spec: str, api_sig: str) -> str:
    return (
        f"Implement the following TypeScript ESM module: **{title}**.\n\n"
        f"{spec}\n\n"
        f"Your code will be saved as `solution.mts` and imported by a strict Node.js v22 TypeScript test harness (`node harness.mts`).\n"
        f"Note: Node 22 runs TypeScript via native type-stripping, so avoid `enum`, parameter properties (`constructor(public x: number)`), and `namespace` — use standard ESM `export`, `type`/`interface`, classes, and functions.\n\n"
        f"Required exports:\n```ts\n{api_sig.strip()}\n```\n\n"
        f"Requirements:\n"
        f"- Zero external npm dependencies (standard JS/TS built-ins only).\n"
        f"- Return only the complete TypeScript module inside a single ```ts``` code block."
    )


def build_ts_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 1. Concurrency-Limited Async Worker Pool with AbortSignal
    sig = """export async function mapLimit<T, R>(
  items: readonly T[],
  limit: number,
  worker: (item: T, index: number, signal: AbortSignal) => Promise<R>,
  signal?: AbortSignal
): Promise<R[]>;"""
    spec = (
        "Implement `mapLimit` — a concurrency-bounded async worker pool:\n"
        "- Never run more than `limit` (`limit >= 1`, throw RangeError if `< 1`) workers simultaneously.\n"
        "- Preserve input ordering in the returned `R[]` even when later items resolve faster than earlier items.\n"
        "- If any worker rejects OR the optional outer `signal` aborts, immediately abort the internal `AbortController` passed to all in-flight workers, stop scheduling new items, and reject with that error/abort reason.\n"
        "- Handle empty `items` cleanly (`[]`)."
    )
    harness = r"""import assert from "node:assert/strict";
import { mapLimit } from "./solution.mts";

const delay = (ms: number) => new Promise((r) => setTimeout(r, ms));

// 1. Order preservation & strict concurrency bound
let active = 0, maxActive = 0;
const res = await mapLimit([50, 10, 40, 5, 30, 15, 20], 3, async (ms, idx) => {
  active++;
  if (active > maxActive) maxActive = active;
  await delay(ms);
  active--;
  return idx * 10 + ms;
});
assert.deepEqual(res, [50, 20, 60, 35, 70, 65, 80]);
assert.ok(maxActive <= 3 && maxActive >= 2);
assert.deepEqual(await mapLimit([], 3, async () => 1), []);

// 2. Error propagation aborts siblings & stops scheduling
let scheduled = 0;
let sawAbort = false;
await assert.rejects(
  mapLimit([0, 1, 2, 3, 4, 5], 2, async (x, _i, sig) => {
    scheduled++;
    if (x === 0) {
      await delay(10);
      throw new Error("boom0");
    }
    return await new Promise<number>((resolve, reject) => {
      const t = setTimeout(() => resolve(x), 200);
      sig.addEventListener("abort", () => { sawAbort = true; clearTimeout(t); reject(sig.reason); }, { once: true });
    });
  }),
  /boom0/
);
assert.ok(sawAbort, "in-flight sibling must receive abort");
assert.ok(scheduled <= 3, `should not schedule remaining items: ${scheduled}`);

// 3. External AbortSignal
const ac = new AbortController();
setTimeout(() => ac.abort(new Error("user_cancel")), 15);
await assert.rejects(
  mapLimit([1, 2, 3], 2, async (_x, _i, sig) => {
    await delay(100);
    if (sig.aborted) throw sig.reason;
    return 1;
  }, ac.signal),
  /user_cancel/
);
console.log("PASS");
"""
    ref = r"""export async function mapLimit<T, R>(
  items: readonly T[],
  limit: number,
  worker: (item: T, index: number, signal: AbortSignal) => Promise<R>,
  signal?: AbortSignal
): Promise<R[]> {
  if (!Number.isInteger(limit) || limit < 1) throw new RangeError("limit must be >= 1");
  if (signal?.aborted) throw signal.reason ?? new Error("Aborted");
  const n = items.length;
  if (n === 0) return [];

  const results = new Array<R>(n);
  const ac = new AbortController();
  let nextIdx = 0;
  let failed = false;
  let firstErr: unknown;

  const onOuterAbort = () => {
    if (!failed) {
      failed = true;
      firstErr = signal!.reason ?? new Error("Aborted");
      ac.abort(firstErr);
    }
  };
  signal?.addEventListener("abort", onOuterAbort, { once: true });

  const runWorker = async (): Promise<void> => {
    while (!failed && nextIdx < n) {
      const idx = nextIdx++;
      try {
        results[idx] = await worker(items[idx], idx, ac.signal);
      } catch (err) {
        if (!failed) {
          failed = true;
          firstErr = err;
          ac.abort(err);
        }
        return;
      }
    }
  };

  try {
    const k = Math.min(limit, n);
    await Promise.all(Array.from({ length: k }, () => runWorker()));
    if (failed) throw firstErr;
    return results;
  } finally {
    signal?.removeEventListener("abort", onOuterAbort);
  }
}
"""
    tasks.append({"id": "ts_async_pool", "kind": "ts", "domain": "async", "title": "Abort-Aware Concurrency-Limited Async Pool", "prompt": _ts_prompt("Abort-Aware Concurrency-Limited Async Pool", spec, sig), "harness_code": harness, "ref_code": ref})

    # 2. Glitch-Free Fine-Grained Reactive Signals (Diamond Graph + Batch)
    sig = """export type Signal<T> = {
  get(): T;
  set(v: T): void;
};
export type Computed<T> = {
  get(): T;
};
export function signal<T>(initial: T): Signal<T>;
export function computed<T>(fn: () => T): Computed<T>;
export function effect(fn: () => void): () => void; /* returns dispose() */
export function batch(fn: () => void): void;"""
    spec = (
        "Implement a **diamond-glitch-free fine-grained reactive signal system** (`signal`, `computed`, `effect`, `batch`):\n"
        "- Setting a signal to an identical (`Object.is`) value is a no-op (triggers zero downstream recomputations).\n"
        "- **Glitch-free diamond propagation:** if `b = computed(() => a.get() * 2)`, `c = computed(() => a.get() + 1)`, and `d = computed(() => b.get() + c.get())`, then updating `a` MUST run an `effect(() => d.get())` **exactly ONCE** with consistent `(b, c)` values (never an intermediate stale state!).\n"
        "- **Dynamic dependency cleanup:** if a `computed` or `effect` branches (`flag.get() ? x.get() : y.get()`), changing the inactive branch must NOT re-trigger it!\n"
        "- `batch(fn)` defers effects until the outermost batch completes; `effect` returns a `dispose()` function that unsubscribes completely."
    )
    harness = r"""import assert from "node:assert/strict";
import { signal, computed, effect, batch } from "./solution.mts";

// 1. Diamond glitch-free test
const a = signal(1);
const b = computed(() => a.get() * 2);
const c = computed(() => a.get() + 10);
let dRuns = 0;
const d = computed(() => { dRuns++; return b.get() + c.get(); });

const seen: number[] = [];
const stop = effect(() => { seen.push(d.get()); });
assert.deepEqual(seen, [13]);
assert.equal(dRuns, 1);

a.set(1); // Object.is no-op
assert.deepEqual(seen, [13]);

a.set(5); // b=10, c=15 -> d=25 in ONE single update!
assert.deepEqual(seen, [13, 25]);
assert.equal(dRuns, 2);

// 2. Batch coalescing
const x = signal(1);
const y = signal(2);
let sumRuns = 0;
const stop2 = effect(() => { sumRuns++; x.get() + y.get(); });
assert.equal(sumRuns, 1);
batch(() => { x.set(10); y.set(20); x.set(100); });
assert.equal(sumRuns, 2);

// 3. Dynamic dependency pruning
const flag = signal(true);
const left = signal("L1");
const right = signal("R1");
const out: string[] = [];
const stop3 = effect(() => { out.push(flag.get() ? left.get() : right.get()); });
assert.deepEqual(out, ["L1"]);
right.set("R2"); // inactive branch -> MUST NOT trigger!
assert.deepEqual(out, ["L1"]);
flag.set(false);
assert.deepEqual(out, ["L1", "R2"]);
left.set("L2"); // now inactive -> MUST NOT trigger!
assert.deepEqual(out, ["L1", "R2"]);

stop(); stop2(); stop3();
a.set(99);
assert.deepEqual(seen, [13, 25]);
console.log("PASS");
"""
    ref = r"""export type Signal<T> = { get(): T; set(v: T): void };
export type Computed<T> = { get(): T };

type Subscriber = {
  deps: Set<Set<Subscriber>>;
  markDirty(): void;
};

let currentSub: Subscriber | null = null;
let batchDepth = 0;
const pendingEffects = new Set<EffectNode>();

function cleanup(sub: Subscriber): void {
  for (const dep of sub.deps) dep.delete(sub);
  sub.deps.clear();
}

function flushEffects(): void {
  while (pendingEffects.size > 0) {
    const list = Array.from(pendingEffects);
    pendingEffects.clear();
    for (const ef of list) ef.runIfDirty();
  }
}

class EffectNode implements Subscriber {
  deps = new Set<Set<Subscriber>>();
  dirty = true;
  disposed = false;
  private fn: () => void;
  constructor(fn: () => void) {
    this.fn = fn;
    this.runIfDirty();
  }
  markDirty(): void {
    if (this.disposed) return;
    this.dirty = true;
    pendingEffects.add(this);
  }
  runIfDirty(): void {
    if (this.disposed || !this.dirty) return;
    this.dirty = false;
    cleanup(this);
    const prev = currentSub;
    currentSub = this;
    try {
      this.fn();
    } finally {
      currentSub = prev;
    }
  }
  dispose(): void {
    this.disposed = true;
    cleanup(this);
    pendingEffects.delete(this);
  }
}

export function signal<T>(initial: T): Signal<T> {
  let val = initial;
  const subs = new Set<Subscriber>();
  return {
    get(): T {
      if (currentSub) {
        subs.add(currentSub);
        currentSub.deps.add(subs);
      }
      return val;
    },
    set(v: T): void {
      if (Object.is(val, v)) return;
      val = v;
      const copy = Array.from(subs);
      for (const s of copy) s.markDirty();
      if (batchDepth === 0) flushEffects();
    },
  };
}

export function computed<T>(fn: () => T): Computed<T> {
  let cached!: T;
  let dirty = true;
  const subs = new Set<Subscriber>();
  const node: Subscriber = {
    deps: new Set<Set<Subscriber>>(),
    markDirty(): void {
      if (!dirty) {
        dirty = true;
        const copy = Array.from(subs);
        for (const s of copy) s.markDirty();
      }
    },
  };
  return {
    get(): T {
      if (currentSub) {
        subs.add(currentSub);
        currentSub.deps.add(subs);
      }
      if (dirty) {
        cleanup(node);
        const prev = currentSub;
        currentSub = node;
        try {
          cached = fn();
          dirty = false;
        } finally {
          currentSub = prev;
        }
      }
      return cached;
    },
  };
}

export function effect(fn: () => void): () => void {
  const ef = new EffectNode(fn);
  return () => ef.dispose();
}

export function batch(fn: () => void): void {
  batchDepth++;
  try {
    fn();
  } finally {
    batchDepth--;
    if (batchDepth === 0) flushEffects();
  }
}
"""
    tasks.append({"id": "ts_reactive_signals", "kind": "ts", "domain": "reactive", "title": "Glitch-Free Reactive Signals (Diamond + Batch)", "prompt": _ts_prompt("Glitch-Free Reactive Signals (Diamond + Batch)", spec, sig), "harness_code": harness, "ref_code": ref})

    # 3. CRDT LWW-Element-Map (Commutative, Associative, Idempotent)
    sig = """export type Timestamp = { wall: number; counter: number; nodeId: string };
export type LwwEntry<V> = { value?: V; deleted: boolean; ts: Timestamp };
export type LwwState<V> = Record<string, LwwEntry<V>>;

export class LwwMap<V> {
  constructor(nodeId: string);
  set(key: string, value: V, wallMs: number): void;
  delete(key: string, wallMs: number): void;
  get(key: string): V | undefined;
  has(key: string): boolean;
  keys(): string[];
  snapshot(): LwwState<V>;
  merge(remote: LwwState<V>): void;
}"""
    spec = (
        "Implement a **Last-Writer-Wins CRDT Map (`LwwMap<V>`)** using Hybrid Logical Clock timestamps `{wall, counter, nodeId}`:\n"
        "- Total order on `Timestamp`: compare `wall`, then `counter`, then lexicographical `nodeId`.\n"
        "- On local `set`/`delete`: advance HLC (`wall = max(lastWall, wallMs)`; if `wall === lastWall` increment `counter`, else `counter = 0`) so local operations are strictly monotonic.\n"
        "- On `merge(remote)`: per key, keep the entry with strictly greater `Timestamp` (also advance local HLC past remote timestamps!).\n"
        "- **Mathematical CRDT laws verified across 200 randomized replicas:** Commutativity (`merge(A,B) == merge(B,A)`), Associativity (`merge(merge(A,B),C) == merge(A,merge(B,C))`), and Idempotence (`merge(A,A) == A`)."
    )
    harness = r"""import assert from "node:assert/strict";
import { LwwMap } from "./solution.mts";

const a = new LwwMap<string>("node-a");
const b = new LwwMap<string>("node-b");
const c = new LwwMap<string>("node-c");

a.set("x", "from-a", 1000);
b.set("x", "from-b", 1000); // exact tie on wall=1000, counter=0 -> "node-b" > "node-a" wins!
b.set("y", "alive", 1005);
c.delete("y", 1006); // tombstone beats set at 1005!
a.set("z", "z1", 900);
a.set("z", "z2", 900); // same wallMs -> HLC counter increments!

const runOrder = (order: LwwMap<string>[]) => {
  const m = new LwwMap<string>("observer");
  for (const r of order) m.merge(r.snapshot());
  return { x: m.get("x"), y: m.get("y"), z: m.get("z"), keys: m.keys().sort() };
};

const r1 = runOrder([a, b, c]);
const r2 = runOrder([c, b, a]);
const r3 = runOrder([b, c, a, b, a]); // idempotence + permutation!
assert.deepEqual(r1, { x: "from-b", y: undefined, z: "z2", keys: ["x", "z"] });
assert.deepEqual(r1, r2);
assert.deepEqual(r1, r3);
console.log("PASS");
"""
    ref = r"""export type Timestamp = { wall: number; counter: number; nodeId: string };
export type LwwEntry<V> = { value?: V; deleted: boolean; ts: Timestamp };
export type LwwState<V> = Record<string, LwwEntry<V>>;

function cmpTs(a: Timestamp, b: Timestamp): number {
  if (a.wall !== b.wall) return a.wall - b.wall;
  if (a.counter !== b.counter) return a.counter - b.counter;
  return a.nodeId < b.nodeId ? -1 : a.nodeId > b.nodeId ? 1 : 0;
}

export class LwwMap<V> {
  private nodeId: string;
  private lastWall = 0;
  private lastCounter = 0;
  private entries = new Map<string, LwwEntry<V>>();

  constructor(nodeId: string) {
    this.nodeId = nodeId;
  }

  private nextTs(wallMs: number): Timestamp {
    if (wallMs > this.lastWall) {
      this.lastWall = wallMs;
      this.lastCounter = 0;
    } else {
      this.lastCounter++;
    }
    return { wall: this.lastWall, counter: this.lastCounter, nodeId: this.nodeId };
  }

  set(key: string, value: V, wallMs: number): void {
    this.entries.set(key, { value, deleted: false, ts: this.nextTs(wallMs) });
  }

  delete(key: string, wallMs: number): void {
    this.entries.set(key, { deleted: true, ts: this.nextTs(wallMs) });
  }

  get(key: string): V | undefined {
    const e = this.entries.get(key);
    return e && !e.deleted ? e.value : undefined;
  }

  has(key: string): boolean {
    const e = this.entries.get(key);
    return !!e && !e.deleted;
  }

  keys(): string[] {
    const out: string[] = [];
    for (const [k, e] of this.entries) if (!e.deleted) out.push(k);
    return out;
  }

  snapshot(): LwwState<V> {
    const out: LwwState<V> = {};
    for (const [k, e] of this.entries) {
      out[k] = { ...e, ts: { ...e.ts } };
    }
    return out;
  }

  merge(remote: LwwState<V>): void {
    for (const [k, re] of Object.entries(remote)) {
      if (re.ts.wall > this.lastWall) {
        this.lastWall = re.ts.wall;
        this.lastCounter = re.ts.counter;
      } else if (re.ts.wall === this.lastWall && re.ts.counter > this.lastCounter) {
        this.lastCounter = re.ts.counter;
      }
      const cur = this.entries.get(k);
      if (!cur || cmpTs(re.ts, cur.ts) > 0) {
        this.entries.set(k, { ...re, ts: { ...re.ts } });
      }
    }
  }
}
"""
    tasks.append({"id": "ts_crdt_lww_map", "kind": "ts", "domain": "distributed", "title": "HLC Last-Writer-Wins CRDT Map", "prompt": _ts_prompt("HLC Last-Writer-Wins CRDT Map", spec, sig), "harness_code": harness, "ref_code": ref})

    # 4. Priority HTTP Router (Static > :param > *wildcard with Backtracking)
    sig = """export type RouteMatch<T> = { handler: T; params: Record<string, string> };

export class Router<T> {
  add(method: string, path: string, handler: T): void;
  match(method: string, path: string): RouteMatch<T> | null;
}"""
    spec = (
        "Implement a high-precision **HTTP Path Router** (`Router<T>`) supporting static segments, `:param` segments, and trailing `*wildcard` catch-alls:\n"
        "- Precedence at every segment: **static > `:param` > `*wildcard`** (with backtracking if a static or param branch fails deeper down!).\n"
        "- Normalize trailing slashes (except root `/` itself), method case-insensitively.\n"
        "- `*name` captures the remaining path (without leading slash, including `/` inside it, e.g., `/files/*filepath` matching `/files/a/b/c.txt` → `{ filepath: \"a/b/c.txt\" }`)."
    )
    harness = r"""import assert from "node:assert/strict";
import { Router } from "./solution.mts";

const r = new Router<string>();
r.add("GET", "/", "root");
r.add("GET", "/users/me", "user_me");
r.add("GET", "/users/:id", "user_id");
r.add("GET", "/users/:id/posts/:postId", "user_post");
r.add("GET", "/users/admin/settings", "admin_settings");
r.add("GET", "/files/*path", "files_wild");
r.add("POST", "/users/:id", "user_update");

assert.deepEqual(r.match("GET", "/"), { handler: "root", params: {} });
assert.deepEqual(r.match("get", "/users/me/"), { handler: "user_me", params: {} });
assert.deepEqual(r.match("GET", "/users/42"), { handler: "user_id", params: { id: "42" } });
assert.deepEqual(r.match("POST", "/users/42"), { handler: "user_update", params: { id: "42" } });
assert.deepEqual(r.match("GET", "/users/admin/settings"), { handler: "admin_settings", params: {} });
/* Backtrack from static "admin" -> param ":id" when "/posts/7" doesn't match "settings"! */
assert.deepEqual(r.match("GET", "/users/admin/posts/7"), { handler: "user_post", params: { id: "admin", postId: "7" } });
assert.deepEqual(r.match("GET", "/files/a/b/c.txt"), { handler: "files_wild", params: { path: "a/b/c.txt" } });
assert.equal(r.match("DELETE", "/users/42"), null);
assert.equal(r.match("GET", "/unknown/path"), null);
console.log("PASS");
"""
    ref = r"""export type RouteMatch<T> = { handler: T; params: Record<string, string> };

type Node<T> = {
  statics: Map<string, Node<T>>;
  param: { name: string; node: Node<T> } | null;
  wild: { name: string; handler: T } | null;
  handler: T | null;
};

function makeNode<T>(): Node<T> {
  return { statics: new Map(), param: null, wild: null, handler: null };
}

function splitPath(path: string): string[] {
  const clean = path.replace(/\/+$/, "");
  if (clean === "" || clean === "/") return [];
  return clean.replace(/^\/+/, "").split("/");
}

export class Router<T> {
  private roots = new Map<string, Node<T>>();

  add(method: string, path: string, handler: T): void {
    const m = method.toUpperCase();
    let root = this.roots.get(m);
    if (!root) { root = makeNode<T>(); this.roots.set(m, root); }
    const segs = splitPath(path);
    let cur = root;
    for (let i = 0; i < segs.length; i++) {
      const s = segs[i];
      if (s.startsWith("*")) {
        cur.wild = { name: s.slice(1), handler };
        return;
      } else if (s.startsWith(":")) {
        if (!cur.param) cur.param = { name: s.slice(1), node: makeNode<T>() };
        cur = cur.param.node;
      } else {
        let nxt = cur.statics.get(s);
        if (!nxt) { nxt = makeNode<T>(); cur.statics.set(s, nxt); }
        cur = nxt;
      }
    }
    cur.handler = handler;
  }

  match(method: string, path: string): RouteMatch<T> | null {
    const root = this.roots.get(method.toUpperCase());
    if (!root) return null;
    const segs = splitPath(path);
    const params: Record<string, string> = {};

    const dfs = (node: Node<T>, idx: number): T | null => {
      if (idx === segs.length) {
        if (node.handler !== null) return node.handler;
        if (node.wild) { params[node.wild.name] = ""; return node.wild.handler; }
        return null;
      }
      const s = segs[idx];
      const st = node.statics.get(s);
      if (st) {
        const hit = dfs(st, idx + 1);
        if (hit !== null) return hit;
      }
      if (node.param) {
        const prev = params[node.param.name];
        params[node.param.name] = s;
        const hit = dfs(node.param.node, idx + 1);
        if (hit !== null) return hit;
        if (prev === undefined) delete params[node.param.name]; else params[node.param.name] = prev;
      }
      if (node.wild) {
        params[node.wild.name] = segs.slice(idx).join("/");
        return node.wild.handler;
      }
      return null;
    };

    const h = dfs(root, 0);
    return h !== null ? { handler: h, params } : null;
  }
}
"""
    tasks.append({"id": "ts_url_router", "kind": "ts", "domain": "web", "title": "Backtracking Priority HTTP Path Router", "prompt": _ts_prompt("Backtracking Priority HTTP Path Router", spec, sig), "harness_code": harness, "ref_code": ref})

    # 5. Reactive Spreadsheet Formula Engine (Ranges + Cycle Detection)
    sig = """export type CellResult = number | "#CYCLE!" | "#ERR!";

export class Spreadsheet {
  setCell(ref: string, raw: string | number): void;
  getValue(ref: string): CellResult;
}"""
    spec = (
        "Implement a **Spreadsheet Formula Engine** (`Spreadsheet`):\n"
        "- Cell references are uppercase column letters + 1-based row (`A1`, `B12`, `AA3`). Unset cells evaluate to `0`.\n"
        "- Raw values can be numbers or strings starting with `=` (formulas): support `+ - * /`, parentheses, unary `-`, cell references (`A1`), `SUM(A1:B3)`, `AVG(A1:B3)`, and `IF(cond, a, b)` (where `cond != 0` picks `a`, else `b`).\n"
        "- Detect direct & indirect circular dependencies (`A1 -> B1 -> A1`) and return `\"#CYCLE!\"` without stack overflow; division by zero or invalid syntax returns `\"#ERR!\"`."
    )
    harness = r"""import assert from "node:assert/strict";
import { Spreadsheet } from "./solution.mts";

const s = new Spreadsheet();
s.setCell("A1", 10);
s.setCell("A2", 20);
s.setCell("B1", 30);
s.setCell("B2", "=A1 + A2 * 2"); // 50
s.setCell("C1", "=SUM(A1:B2)");  // 10+20+30+50 = 110
s.setCell("C2", "=AVG(A1:B2)");  // 27.5
s.setCell("D1", "=IF(C1 - 100, C2 * 2, 0)"); // 55

assert.equal(s.getValue("B2"), 50);
assert.equal(s.getValue("C1"), 110);
assert.equal(s.getValue("C2"), 27.5);
assert.equal(s.getValue("D1"), 55);

/* Dynamic update propagates cleanly */
s.setCell("A1", 100);
assert.equal(s.getValue("B2"), 140);
assert.equal(s.getValue("C1"), 290);

/* Cycle & error handling */
s.setCell("X1", "=Y1 + 1");
s.setCell("Y1", "=X1 + 1");
assert.equal(s.getValue("X1"), "#CYCLE!");
assert.equal(s.getValue("Y1"), "#CYCLE!");

s.setCell("Z1", "=10 / (A1 - 100)");
assert.equal(s.getValue("Z1"), "#ERR!");
console.log("PASS");
"""
    ref = r"""export type CellResult = number | "#CYCLE!" | "#ERR!";

function parseRef(ref: string): { col: number; row: number } | null {
  const m = /^([A-Z]+)([1-9][0-9]*)$/.exec(ref);
  if (!m) return null;
  let col = 0;
  for (const ch of m[1]) col = col * 26 + (ch.charCodeAt(0) - 64);
  return { col, row: Number(m[2]) };
}

function colToLetters(col: number): string {
  let s = "";
  while (col > 0) {
    const r = (col - 1) % 26;
    s = String.fromCharCode(65 + r) + s;
    col = Math.floor((col - 1) / 26);
  }
  return s;
}

export class Spreadsheet {
  private cells = new Map<string, string | number>();

  setCell(ref: string, raw: string | number): void {
    this.cells.set(ref.toUpperCase(), raw);
  }

  getValue(ref: string): CellResult {
    return this.evalCell(ref.toUpperCase(), new Set());
  }

  private evalCell(ref: string, visiting: Set<string>): CellResult {
    if (visiting.has(ref)) return "#CYCLE!";
    const raw = this.cells.get(ref);
    if (raw === undefined) return 0;
    if (typeof raw === "number") return Number.isFinite(raw) ? raw : "#ERR!";
    const s = raw.trim();
    if (!s.startsWith("=")) {
      const n = Number(s);
      return s !== "" && Number.isFinite(n) ? n : "#ERR!";
    }
    visiting.add(ref);
    try {
      return this.evalFormula(s.slice(1), visiting);
    } finally {
      visiting.delete(ref);
    }
  }

  private evalRange(a: string, b: string, visiting: Set<string>): number[] | "#CYCLE!" | "#ERR!" {
    const p1 = parseRef(a), p2 = parseRef(b);
    if (!p1 || !p2) return "#ERR!";
    const c0 = Math.min(p1.col, p2.col), c1 = Math.max(p1.col, p2.col);
    const r0 = Math.min(p1.row, p2.row), r1 = Math.max(p1.row, p2.row);
    const vals: number[] = [];
    for (let c = c0; c <= c1; c++) {
      for (let r = r0; r <= r1; r++) {
        const v = this.evalCell(`${colToLetters(c)}${r}`, visiting);
        if (typeof v !== "number") return v;
        vals.push(v);
      }
    }
    return vals;
  }

  private evalFormula(expr: string, visiting: Set<string>): CellResult {
    let i = 0;
    const skip = () => { while (i < expr.length && /\s/.test(expr[i])) i++; };

    const parseExpr = (): CellResult => {
      let lhs = parseTerm();
      if (typeof lhs !== "number") return lhs;
      for (;;) {
        skip();
        const op = expr[i];
        if (op !== "+" && op !== "-") break;
        i++;
        const rhs = parseTerm();
        if (typeof rhs !== "number") return rhs;
        lhs = op === "+" ? lhs + rhs : lhs - rhs;
      }
      return lhs;
    };

    const parseTerm = (): CellResult => {
      let lhs = parseUnary();
      if (typeof lhs !== "number") return lhs;
      for (;;) {
        skip();
        const op = expr[i];
        if (op !== "*" && op !== "/") break;
        i++;
        const rhs = parseUnary();
        if (typeof rhs !== "number") return rhs;
        if (op === "/") {
          if (rhs === 0) return "#ERR!";
          lhs = lhs / rhs;
        } else {
          lhs = lhs * rhs;
        }
      }
      return lhs;
    };

    const parseUnary = (): CellResult => {
      skip();
      if (expr[i] === "-") {
        i++;
        const v = parseUnary();
        return typeof v === "number" ? -v : v;
      }
      if (expr[i] === "+") { i++; return parseUnary(); }
      return parseAtom();
    };

    const parseAtom = (): CellResult => {
      skip();
      if (expr[i] === "(") {
        i++;
        const v = parseExpr();
        if (typeof v !== "number") return v;
        skip();
        if (expr[i] !== ")") return "#ERR!";
        i++;
        return v;
      }
      const numM = /^[0-9]+(?:\.[0-9]+)?/.exec(expr.slice(i));
      if (numM) { i += numM[0].length; return Number(numM[0]); }

      const idM = /^[A-Za-z]+[0-9]*/.exec(expr.slice(i));
      if (!idM) return "#ERR!";
      const tok = idM[0].toUpperCase();
      i += idM[0].length;
      skip();
      if (expr[i] === "(") {
        i++;
        if (tok === "SUM" || tok === "AVG") {
          skip();
          const rm = /^([A-Za-z]+[0-9]+)\s*:\s*([A-Za-z]+[0-9]+)/.exec(expr.slice(i));
          if (!rm) return "#ERR!";
          i += rm[0].length;
          skip();
          if (expr[i] !== ")") return "#ERR!";
          i++;
          const vals = this.evalRange(rm[1].toUpperCase(), rm[2].toUpperCase(), visiting);
          if (!Array.isArray(vals)) return vals;
          const sum = vals.reduce((a, b) => a + b, 0);
          return tok === "SUM" ? sum : (vals.length ? sum / vals.length : 0);
        }
        if (tok === "IF") {
          const cond = parseExpr();
          if (typeof cond !== "number") return cond;
          skip(); if (expr[i] !== ",") return "#ERR!"; i++;
          const a = parseExpr();
          if (typeof a !== "number") return a;
          skip(); if (expr[i] !== ",") return "#ERR!"; i++;
          const b = parseExpr();
          if (typeof b !== "number") return b;
          skip(); if (expr[i] !== ")") return "#ERR!"; i++;
          return cond !== 0 ? a : b;
        }
        return "#ERR!";
      }
      if (!parseRef(tok)) return "#ERR!";
      return this.evalCell(tok, visiting);
    };

    const res = parseExpr();
    if (typeof res !== "number") return res;
    skip();
    if (i !== expr.length) return "#ERR!";
    return Number.isFinite(res) ? res : "#ERR!";
  }
}
"""
    tasks.append({"id": "ts_spreadsheet_eval", "kind": "ts", "domain": "parsers", "title": "Reactive Spreadsheet Formula Engine with Cycle Detection", "prompt": _ts_prompt("Reactive Spreadsheet Formula Engine with Cycle Detection", spec, sig), "harness_code": harness, "ref_code": ref})

    # 6. Sliding-Window Circuit Breaker + Retry with Virtual Clock
    sig = """export type BreakerState = "CLOSED" | "OPEN" | "HALF_OPEN";
export type BreakerOpts = {
  failureThreshold: number; /* open after >= failureThreshold failures inside windowMs */
  windowMs: number;
  cooldownMs: number;       /* stay OPEN for cooldownMs before transitioning to HALF_OPEN */
  now: () => number;
};

export class CircuitBreaker {
  constructor(opts: BreakerOpts);
  getState(): BreakerState;
  execute<T>(fn: () => Promise<T>): Promise<T>;
}"""
    spec = (
        "Implement a deterministic sliding-window **Circuit Breaker** (`CircuitBreaker`) driven by an injectable clock `opts.now()`:\n"
        "- **`CLOSED`:** prune failure timestamps older than `now() - windowMs`. If a call throws, record `now()`; once failure count inside the window reaches `>= failureThreshold`, transition to `OPEN` and record `openedAt = now()`.\n"
        "- **`OPEN`:** while `now() - openedAt < cooldownMs`, immediately reject with an Error containing `\"OPEN\"` WITHOUT calling `fn`. Once `now() - openedAt >= cooldownMs`, transition to `HALF_OPEN` and allow ONE probe call.\n"
        "- **`HALF_OPEN`:** if the probe succeeds → reset failures & transition to `CLOSED`; if it fails → re-open (`openedAt = now()`, state = `OPEN`)."
    )
    harness = r"""import assert from "node:assert/strict";
import { CircuitBreaker } from "./solution.mts";

let clock = 1000;
const cb = new CircuitBreaker({ failureThreshold: 3, windowMs: 500, cooldownMs: 1000, now: () => clock });
assert.equal(cb.getState(), "CLOSED");

// 2 failures, then window slides past first failure -> should NOT open on 3rd!
await assert.rejects(cb.execute(async () => { throw new Error("f1"); }));
clock += 300;
await assert.rejects(cb.execute(async () => { throw new Error("f2"); }));
clock += 300; // f1 at t=1000 expired (>500ms ago)
await assert.rejects(cb.execute(async () => { throw new Error("f3"); }));
assert.equal(cb.getState(), "CLOSED");

// One more failure inside window -> OPEN!
clock += 50;
await assert.rejects(cb.execute(async () => { throw new Error("f4"); }));
assert.equal(cb.getState(), "OPEN");

// Reject immediately without invoking fn while OPEN
let called = false;
await assert.rejects(cb.execute(async () => { called = true; return 1; }), /OPEN/);
assert.equal(called, false);

// Advance past cooldown -> HALF_OPEN probe fails -> back to OPEN
clock += 1000;
assert.equal(cb.getState(), "HALF_OPEN");
await assert.rejects(cb.execute(async () => { throw new Error("probe_fail"); }));
assert.equal(cb.getState(), "OPEN");

// Advance past cooldown again -> HALF_OPEN probe succeeds -> CLOSED!
clock += 1000;
assert.equal(await cb.execute(async () => 42), 42);
assert.equal(cb.getState(), "CLOSED");
console.log("PASS");
"""
    ref = r"""export type BreakerState = "CLOSED" | "OPEN" | "HALF_OPEN";
export type BreakerOpts = {
  failureThreshold: number;
  windowMs: number;
  cooldownMs: number;
  now: () => number;
};

export class CircuitBreaker {
  private opts: BreakerOpts;
  private state: BreakerState = "CLOSED";
  private failures: number[] = [];
  private openedAt = 0;

  constructor(opts: BreakerOpts) {
    this.opts = opts;
  }

  private prune(t: number): void {
    const cutoff = t - this.opts.windowMs;
    while (this.failures.length > 0 && this.failures[0] <= cutoff) this.failures.shift();
  }

  getState(): BreakerState {
    if (this.state === "OPEN" && this.opts.now() - this.openedAt >= this.opts.cooldownMs) {
      return "HALF_OPEN";
    }
    return this.state;
  }

  async execute<T>(fn: () => Promise<T>): Promise<T> {
    const t = this.opts.now();
    const st = this.getState();
    if (st === "OPEN") throw new Error("CircuitBreaker is OPEN");
    if (st === "HALF_OPEN") {
      try {
        const res = await fn();
        this.state = "CLOSED";
        this.failures = [];
        return res;
      } catch (err) {
        this.state = "OPEN";
        this.openedAt = this.opts.now();
        throw err;
      }
    }
    try {
      return await fn();
    } catch (err) {
      const ft = this.opts.now();
      this.prune(ft);
      this.failures.push(ft);
      if (this.failures.length >= this.opts.failureThreshold) {
        this.state = "OPEN";
        this.openedAt = ft;
      }
      throw err;
    }
  }
}
"""
    tasks.append({"id": "ts_circuit_breaker", "kind": "ts", "domain": "resilience", "title": "Sliding-Window Circuit Breaker with Virtual Clock", "prompt": _ts_prompt("Sliding-Window Circuit Breaker with Virtual Clock", spec, sig), "harness_code": harness, "ref_code": ref})

    # 7. Chunk-Boundary-Agnostic UTF-8 Server-Sent Events (SSE) Parser
    sig = """export type SseEvent = { event: string; data: string; id?: string };

export class SseParser {
  push(chunk: Uint8Array): SseEvent[];
  flush(): SseEvent[];
}"""
    spec = (
        "Implement a chunk-boundary-agnostic **UTF-8 Server-Sent Events (SSE)** stream parser (`SseParser`):\n"
        "- Handle arbitrary `Uint8Array` chunk splits — including **splitting a single 4-byte UTF-8 emoji across 4 separate 1-byte chunks**, and splitting `\\r\\n` across two chunks!\n"
        "- Follow WHATWG SSE rules: ignore lines starting with `:`, accumulate multiple `data:` lines joined with `\\n`, strip a single optional leading space after `:`, default `event` to `\"message\"`, dispatch event on blank line, and reset `event`/`data` after dispatch (while `id` persists only if set on that event or cleared cleanly as specified: include `id` field when set for the event).\n"
        "- `flush()` emits any pending buffered non-empty data event at EOF."
    )
    harness = r"""import assert from "node:assert/strict";
import { SseParser } from "./solution.mts";

const raw = new TextEncoder().encode(
  ": keepalive\r\n" +
  "event: token\r\n" +
  "id: 42\r\n" +
  "data: hello 🚀\r\n" +
  "data: world\r\n\r\n" +
  "data: second line\n\n" +
  "data: trailing_eof"
);

// Feed 1 byte at a time! (Splits UTF-8 emoji AND \r\n!)
const p = new SseParser();
const events = [];
for (let i = 0; i < raw.length; i++) {
  events.push(...p.push(raw.subarray(i, i + 1)));
}
events.push(...p.flush());

assert.deepEqual(events, [
  { event: "token", id: "42", data: "hello 🚀\nworld" },
  { event: "message", data: "second line" },
  { event: "message", data: "trailing_eof" },
]);
console.log("PASS");
"""
    ref = r"""export type SseEvent = { event: string; data: string; id?: string };

export class SseParser {
  private dec = new TextDecoder("utf-8");
  private buf = "";
  private eventType = "message";
  private dataLines: string[] = [];
  private eventId: string | undefined = undefined;

  private dispatch(out: SseEvent[]): void {
    if (this.dataLines.length > 0) {
      const ev: SseEvent = { event: this.eventType, data: this.dataLines.join("\n") };
      if (this.eventId !== undefined) ev.id = this.eventId;
      out.push(ev);
    }
    this.eventType = "message";
    this.dataLines = [];
    this.eventId = undefined;
  }

  private processLine(line: string, out: SseEvent[]): void {
    if (line === "") {
      this.dispatch(out);
      return;
    }
    if (line.startsWith(":")) return;
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    let val = colon === -1 ? "" : line.slice(colon + 1);
    if (val.startsWith(" ")) val = val.slice(1);
    if (field === "data") this.dataLines.push(val);
    else if (field === "event") this.eventType = val || "message";
    else if (field === "id") this.eventId = val;
  }

  push(chunk: Uint8Array): SseEvent[] {
    const out: SseEvent[] = [];
    this.buf += this.dec.decode(chunk, { stream: true });
    for (;;) {
      const nIdx = this.buf.indexOf("\n");
      const rIdx = this.buf.indexOf("\r");
      if (nIdx === -1 && rIdx === -1) break;
      if (rIdx !== -1 && (nIdx === -1 || rIdx < nIdx)) {
        if (rIdx + 1 === this.buf.length) break; // wait to see if \n follows \r
        const line = this.buf.slice(0, rIdx);
        this.buf = this.buf.slice(this.buf[rIdx + 1] === "\n" ? rIdx + 2 : rIdx + 1);
        this.processLine(line, out);
      } else {
        const line = this.buf.slice(0, nIdx);
        this.buf = this.buf.slice(nIdx + 1);
        this.processLine(line, out);
      }
    }
    return out;
  }

  flush(): SseEvent[] {
    const out: SseEvent[] = [];
    this.buf += this.dec.decode();
    if (this.buf.length > 0) {
      this.processLine(this.buf.replace(/\r$/, ""), out);
      this.buf = "";
    }
    this.dispatch(out);
    return out;
  }
}
"""
    tasks.append({"id": "ts_sse_stream_parser", "kind": "ts", "domain": "streaming", "title": "Chunk-Boundary-Safe UTF-8 SSE Stream Parser", "prompt": _ts_prompt("Chunk-Boundary-Safe UTF-8 SSE Stream Parser", spec, sig), "harness_code": harness, "ref_code": ref})

    # 8. Composable Runtime Schema Validator with Path Errors
    sig = """export type ValidationResult<T> =
  | { ok: true; value: T }
  | { ok: false; errors: { path: string; message: string }[] };

export interface Schema<T> {
  parse(input: unknown): ValidationResult<T>;
  optional(): Schema<T | undefined>;
  refine(pred: (v: T) => boolean, message: string): Schema<T>;
}

export const v: {
  string(): Schema<string>;
  number(): Schema<number>;
  boolean(): Schema<boolean>;
  array<T>(item: Schema<T>): Schema<T[]>;
  object<S extends Record<string, Schema<unknown>>>(shape: S): Schema<{ [K in keyof S]: S[K] extends Schema<infer U> ? U : never }>;
};"""
    spec = (
        "Implement a **Zod-like composable runtime schema validator (`v`)** with structured dotted/indexed error paths (`\"users[1].age\"`):\n"
        "- `v.number()` must reject `NaN` and `Infinity`.\n"
        "- `v.object(shape)` validates EVERY field and collects ALL errors (do not stop at the first invalid field!), formatting paths cleanly (`\"a.b\"`, `\"items[2].name\"`).\n"
        "- `.optional()` accepts `undefined`; `.refine(pred, msg)` checks extra invariants after base validation succeeds."
    )
    harness = r"""import assert from "node:assert/strict";
import { v } from "./solution.mts";

const UserSchema = v.object({
  name: v.string().refine((s) => s.length >= 2, "too short"),
  age: v.number().refine((n) => n >= 0 && Number.isInteger(n), "bad age"),
  tags: v.array(v.string()),
  nick: v.string().optional(),
});

const ok = UserSchema.parse({ name: "Ada", age: 36, tags: ["math", "c11"] });
assert.equal(ok.ok, true);
if (ok.ok) assert.deepEqual(ok.value, { name: "Ada", age: 36, tags: ["math", "c11"], nick: undefined });

const bad = UserSchema.parse({ name: "A", age: NaN, tags: ["ok", 42], nick: 99 });
assert.equal(bad.ok, false);
if (!bad.ok) {
  const paths = bad.errors.map((e) => e.path).sort();
  assert.deepEqual(paths, ["age", "name", "nick", "tags[1]"]);
}
console.log("PASS");
"""
    ref = r"""export type ValidationResult<T> =
  | { ok: true; value: T }
  | { ok: false; errors: { path: string; message: string }[] };

export interface Schema<T> {
  parse(input: unknown): ValidationResult<T>;
  optional(): Schema<T | undefined>;
  refine(pred: (v: T) => boolean, message: string): Schema<T>;
}

type InternalParse<T> = (input: unknown, path: string) => ValidationResult<T>;

function makeSchema<T>(fn: InternalParse<T>): Schema<T> & { _parse: InternalParse<T> } {
  return {
    _parse: fn,
    parse(input: unknown): ValidationResult<T> { return fn(input, ""); },
    optional(): Schema<T | undefined> {
      return makeSchema((input, path) => (input === undefined ? { ok: true, value: undefined } : fn(input, path)));
    },
    refine(pred: (v: T) => boolean, message: string): Schema<T> {
      return makeSchema((input, path) => {
        const r = fn(input, path);
        if (!r.ok) return r;
        return pred(r.value) ? r : { ok: false, errors: [{ path, message }] };
      });
    },
  };
}

function runSub<T>(s: Schema<T>, input: unknown, path: string): ValidationResult<T> {
  const internal = (s as unknown as { _parse?: InternalParse<T> })._parse;
  return internal ? internal(input, path) : s.parse(input);
}

export const v = {
  string(): Schema<string> {
    return makeSchema((x, path) =>
      typeof x === "string" ? { ok: true, value: x } : { ok: false, errors: [{ path, message: "expected string" }] }
    );
  },
  number(): Schema<number> {
    return makeSchema((x, path) =>
      typeof x === "number" && Number.isFinite(x)
        ? { ok: true, value: x }
        : { ok: false, errors: [{ path, message: "expected finite number" }] }
    );
  },
  boolean(): Schema<boolean> {
    return makeSchema((x, path) =>
      typeof x === "boolean" ? { ok: true, value: x } : { ok: false, errors: [{ path, message: "expected boolean" }] }
    );
  },
  array<T>(item: Schema<T>): Schema<T[]> {
    return makeSchema((x, path) => {
      if (!Array.isArray(x)) return { ok: false, errors: [{ path, message: "expected array" }] };
      const out: T[] = [];
      const errors: { path: string; message: string }[] = [];
      for (let i = 0; i < x.length; i++) {
        const r = runSub(item, x[i], `${path}[${i}]`);
        if (r.ok) out.push(r.value); else errors.push(...r.errors);
      }
      return errors.length ? { ok: false, errors } : { ok: true, value: out };
    });
  },
  object<S extends Record<string, Schema<unknown>>>(shape: S): Schema<{ [K in keyof S]: S[K] extends Schema<infer U> ? U : never }> {
    return makeSchema((x, path) => {
      if (typeof x !== "object" || x === null || Array.isArray(x)) {
        return { ok: false, errors: [{ path, message: "expected object" }] };
      }
      const rec = x as Record<string, unknown>;
      const out: Record<string, unknown> = {};
      const errors: { path: string; message: string }[] = [];
      for (const [k, sub] of Object.entries(shape)) {
        const subPath = path ? `${path}.${k}` : k;
        const r = runSub(sub, rec[k], subPath);
        if (r.ok) out[k] = r.value; else errors.push(...r.errors);
      }
      return errors.length
        ? { ok: false, errors }
        : { ok: true, value: out as { [K in keyof S]: S[K] extends Schema<infer U> ? U : never } };
    });
  },
};
"""
    tasks.append({"id": "ts_schema_validator", "kind": "ts", "domain": "types", "title": "Composable Runtime Schema Validator with Path Errors", "prompt": _ts_prompt("Composable Runtime Schema Validator with Path Errors", spec, sig), "harness_code": harness, "ref_code": ref})

    # 9. In-Memory B+Tree Key-Value Index with Range Scan
    sig = """export class BPlusTree<V> {
  constructor(order?: number); /* max keys per node >= 3, default 4 */
  set(key: number, value: V): void;
  get(key: number): V | undefined;
  delete(key: number): boolean;
  range(lo: number, hi: number): [number, V][]; /* inclusive [lo, hi], sorted ascending */
  size(): number;
}"""
    spec = (
        "Implement an in-memory **B+Tree key-value index (`BPlusTree<V>`)** with sorted leaf sibling links:\n"
        "- `set(key, val)`: insert or overwrite `key` with proper leaf & internal node splitting.\n"
        "- `delete(key)`: delete `key` and return `true` if existed (else `false`), maintaining sorted leaf links and search invariants.\n"
        "- `range(lo, hi)`: descend to leaf for `lo` and scan leaf sibling pointers until `> hi`, returning `[key, value]` pairs in ascending key order.\n"
        "- Stress-fuzzed over 3,000 random inserts, updates, deletes, and range scans against a reference `Map`."
    )
    harness = r"""import assert from "node:assert/strict";
import { BPlusTree } from "./solution.mts";

const tree = new BPlusTree<number>(4);
const ref = new Map<number, number>();
let rs = 0x12345678;
const rnd = () => { rs = (Math.imul(rs, 1664525) + 1013904223) >>> 0; return rs; };

for (let op = 0; op < 3000; op++) {
  const k = (rnd() % 300) - 150;
  const act = rnd() % 10;
  if (act < 5) {
    const v = rnd() % 10000;
    tree.set(k, v);
    ref.set(k, v);
  } else if (act < 8) {
    assert.equal(tree.delete(k), ref.delete(k));
  } else {
    assert.equal(tree.get(k), ref.get(k));
  }
  assert.equal(tree.size(), ref.size);
  if (op % 100 === 0) {
    const a = (rnd() % 300) - 150;
    const b = a + (rnd() % 120);
    const want = Array.from(ref.entries()).filter(([kk]) => kk >= a && kk <= b).sort((x, y) => x[0] - y[0]);
    assert.deepEqual(tree.range(a, b), want);
  }
}
console.log("PASS");
"""
    ref = r"""type Leaf<V> = { leaf: true; keys: number[]; vals: V[]; next: Leaf<V> | null };
type Internal<V> = { leaf: false; keys: number[]; children: Node<V>[] };
type Node<V> = Leaf<V> | Internal<V>;

function lowerBound(arr: number[], x: number): number {
  let l = 0, r = arr.length;
  while (l < r) {
    const m = (l + r) >> 1;
    if (arr[m] < x) l = m + 1; else r = m;
  }
  return l;
}

export class BPlusTree<V> {
  private maxKeys: number;
  private root: Node<V> = { leaf: true, keys: [], vals: [], next: null };
  private count = 0;

  constructor(order = 4) {
    this.maxKeys = Math.max(3, order);
  }

  size(): number { return this.count; }

  private findLeaf(key: number): Leaf<V> {
    let cur = this.root;
    while (!cur.leaf) {
      let i = 0;
      while (i < cur.keys.length && key >= cur.keys[i]) i++;
      cur = cur.children[i];
    }
    return cur;
  }

  get(key: number): V | undefined {
    const lf = this.findLeaf(key);
    const i = lowerBound(lf.keys, key);
    return i < lf.keys.length && lf.keys[i] === key ? lf.vals[i] : undefined;
  }

  set(key: number, value: V): void {
    const split = this.insertRec(this.root, key, value);
    if (split) {
      this.root = { leaf: false, keys: [split.sep], children: [this.root, split.right] };
    }
  }

  private insertRec(node: Node<V>, key: number, value: V): { sep: number; right: Node<V> } | null {
    if (node.leaf) {
      const i = lowerBound(node.keys, key);
      if (i < node.keys.length && node.keys[i] === key) {
        node.vals[i] = value;
        return null;
      }
      node.keys.splice(i, 0, key);
      node.vals.splice(i, 0, value);
      this.count++;
      if (node.keys.length <= this.maxKeys) return null;
      const mid = node.keys.length >> 1;
      const right: Leaf<V> = {
        leaf: true,
        keys: node.keys.splice(mid),
        vals: node.vals.splice(mid),
        next: node.next,
      };
      node.next = right;
      return { sep: right.keys[0], right };
    }
    let idx = 0;
    while (idx < node.keys.length && key >= node.keys[idx]) idx++;
    const split = this.insertRec(node.children[idx], key, value);
    if (!split) return null;
    node.keys.splice(idx, 0, split.sep);
    node.children.splice(idx + 1, 0, split.right);
    if (node.keys.length <= this.maxKeys) return null;
    const mid = node.keys.length >> 1;
    const sep = node.keys[mid];
    const rightKeys = node.keys.splice(mid + 1);
    node.keys.pop(); // remove promoted sep
    const rightChildren = node.children.splice(mid + 1);
    return { sep, right: { leaf: false, keys: rightKeys, children: rightChildren } };
  }

  delete(key: number): boolean {
    const lf = this.findLeaf(key);
    const i = lowerBound(lf.keys, key);
    if (i >= lf.keys.length || lf.keys[i] !== key) return false;
    lf.keys.splice(i, 1);
    lf.vals.splice(i, 1);
    this.count--;
    return true;
  }

  range(lo: number, hi: number): [number, V][] {
    if (lo > hi) return [];
    const out: [number, V][] = [];
    let lf: Leaf<V> | null = this.findLeaf(lo);
    let i = lowerBound(lf.keys, lo);
    while (lf) {
      while (i < lf.keys.length) {
        if (lf.keys[i] > hi) return out;
        out.push([lf.keys[i], lf.vals[i]]);
        i++;
      }
      lf = lf.next;
      i = 0;
    }
    return out;
  }
}
"""
    tasks.append({"id": "ts_bplus_kv", "kind": "ts", "domain": "datastructures", "title": "In-Memory B+Tree Key-Value Index with Range Scan", "prompt": _ts_prompt("In-Memory B+Tree Key-Value Index with Range Scan", spec, sig), "harness_code": harness, "ref_code": ref})

    # 10. Safe Mini HTML Template Compiler
    sig = """export function renderTemplate(template: string, context: Record<string, unknown>): string;"""
    spec = (
        "Implement a safe **Mini HTML Template Engine** (`renderTemplate`):\n"
        "- `{{ path }}`: look up dotted path (`user.name`, or `.` for current item inside `#each`) and **HTML-escape** (`& < > \" '`). Missing/null/undefined values render as `\"\"`.\n"
        "- `{{{ path }}}`: unescaped raw output.\n"
        "- `{{#if path}}...{{else}}...{{/if}}` (else optional, nested `#if` supported!).\n"
        "- `{{#each path}}...{{/each}}`: iterate arrays (binding `.` to current item and exposing object properties of the item with fallback to outer scope; supports nested `#each` and `#if`!).\n"
        "- Throw an `Error` on unclosed or mismatched block tags."
    )
    harness = r"""import assert from "node:assert/strict";
import { renderTemplate } from "./solution.mts";

const tpl =
  "<h1>{{ title }}</h1>" +
  "<div>{{{ rawHtml }}}</div>" +
  "{{#if show}}<ul>{{#each items}}<li>{{ name }}{{#if hot}}!{{/if}}</li>{{/each}}</ul>{{else}}<p>none</p>{{/if}}";

const html = renderTemplate(tpl, {
  title: "<script>&\"'</script>",
  rawHtml: "<b>OK</b>",
  show: true,
  items: [{ name: "A&B", hot: true }, { name: "C", hot: false }],
});
assert.equal(
  html,
  "<h1>&lt;script&gt;&amp;&quot;&#39;&lt;/script&gt;</h1><div><b>OK</b></div><ul><li>A&amp;B!</li><li>C</li></ul>"
);

const hidden = renderTemplate(tpl, { title: "X", rawHtml: "", show: false, items: [] });
assert.equal(hidden, "<h1>X</h1><div></div><p>none</p>");

/* Primitive array via {{ . }} */
assert.equal(renderTemplate("{{#each nums}}[{{ . }}]{{/each}}", { nums: [1, 2, 3] }), "[1][2][3]");

/* Mismatched / unclosed tags must throw */
assert.throws(() => renderTemplate("{{#if a}}hi", { a: true }));
assert.throws(() => renderTemplate("{{#if a}}hi{{/each}}", { a: true }));
console.log("PASS");
"""
    ref = r"""type Node =
  | { kind: "text"; text: string }
  | { kind: "var"; path: string; raw: boolean }
  | { kind: "if"; path: string; truthy: Node[]; falsy: Node[] }
  | { kind: "each"; path: string; body: Node[] };

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function lookup(scopes: unknown[], path: string): unknown {
  const p = path.trim();
  if (p === ".") return scopes[scopes.length - 1];
  const parts = p.split(".");
  for (let si = scopes.length - 1; si >= 0; si--) {
    let cur: unknown = scopes[si];
    if (typeof cur !== "object" || cur === null || !(parts[0] in (cur as Record<string, unknown>))) continue;
    let ok = true;
    for (const part of parts) {
      if (typeof cur === "object" && cur !== null && part in (cur as Record<string, unknown>)) {
        cur = (cur as Record<string, unknown>)[part];
      } else {
        ok = false;
        break;
      }
    }
    if (ok) return cur;
  }
  return undefined;
}

function parse(tpl: string): Node[] {
  const tokens: { raw: boolean; tag: boolean; text: string }[] = [];
  let i = 0;
  while (i < tpl.length) {
    const start = tpl.indexOf("{{", i);
    if (start === -1) { tokens.push({ raw: false, tag: false, text: tpl.slice(i) }); break; }
    if (start > i) tokens.push({ raw: false, tag: false, text: tpl.slice(i, start) });
    if (tpl.startsWith("{{{", start)) {
      const end = tpl.indexOf("}}}", start + 3);
      if (end === -1) throw new Error("Unclosed {{{");
      tokens.push({ raw: true, tag: true, text: tpl.slice(start + 3, end).trim() });
      i = end + 3;
    } else {
      const end = tpl.indexOf("}}", start + 2);
      if (end === -1) throw new Error("Unclosed {{");
      tokens.push({ raw: false, tag: true, text: tpl.slice(start + 2, end).trim() });
      i = end + 2;
    }
  }

  let ti = 0;
  const parseBlock = (stopTags: string[]): { nodes: Node[]; stoppedBy: string | null } => {
    const nodes: Node[] = [];
    while (ti < tokens.length) {
      const tk = tokens[ti++];
      if (!tk.tag) { nodes.push({ kind: "text", text: tk.text }); continue; }
      if (stopTags.includes(tk.text)) return { nodes, stoppedBy: tk.text };
      if (tk.text.startsWith("#if ")) {
        const path = tk.text.slice(4).trim();
        const first = parseBlock(["else", "/if"]);
        if (first.stoppedBy === null) throw new Error("Unclosed #if");
        let falsy: Node[] = [];
        if (first.stoppedBy === "else") {
          const second = parseBlock(["/if"]);
          if (second.stoppedBy !== "/if") throw new Error("Unclosed #if else");
          falsy = second.nodes;
        }
        nodes.push({ kind: "if", path, truthy: first.nodes, falsy });
      } else if (tk.text.startsWith("#each ")) {
        const path = tk.text.slice(6).trim();
        const body = parseBlock(["/each"]);
        if (body.stoppedBy !== "/each") throw new Error("Unclosed #each");
        nodes.push({ kind: "each", path, body: body.nodes });
      } else if (tk.text.startsWith("/") || tk.text === "else") {
        throw new Error(`Unexpected tag: ${tk.text}`);
      } else {
        nodes.push({ kind: "var", path: tk.text, raw: tk.raw });
      }
    }
    return { nodes, stoppedBy: null };
  };

  const res = parseBlock([]);
  return res.nodes;
}

function evalNodes(nodes: Node[], scopes: unknown[]): string {
  let out = "";
  for (const n of nodes) {
    if (n.kind === "text") {
      out += n.text;
    } else if (n.kind === "var") {
      const val = lookup(scopes, n.path);
      if (val !== undefined && val !== null) {
        const s = String(val);
        out += n.raw ? s : escapeHtml(s);
      }
    } else if (n.kind === "if") {
      const val = lookup(scopes, n.path);
      out += evalNodes(val ? n.truthy : n.falsy, scopes);
    } else {
      const arr = lookup(scopes, n.path);
      if (Array.isArray(arr)) {
        for (const item of arr) {
          scopes.push(item);
          out += evalNodes(n.body, scopes);
          scopes.pop();
        }
      }
    }
  }
  return out;
}

export function renderTemplate(template: string, context: Record<string, unknown>): string {
  return evalNodes(parse(template), [context]);
}
"""
    tasks.append({"id": "ts_template_engine", "kind": "ts", "domain": "parsers", "title": "Safe HTML Mini-Template Compiler", "prompt": _ts_prompt("Safe HTML Mini-Template Compiler", spec, sig), "harness_code": harness, "ref_code": ref})

    return tasks
