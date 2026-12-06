#!/usr/bin/env python3
"""100% MIT-licensed Pure-CPU Silent Multi-Hop Latent-State Generator (v3).

Generates zero-CoT (`mode="direct"`, empty reasoning) multi-hop state-composition tasks
specifically designed to strengthen DeepSeek V4.1's `hc_mult=4` recurrent core (`loop_state_gain`).

Because the assistant is required to output ONLY the exact final answer with no scratchpad,
a single pass (`T=1`) has to compress all hops into one forward depth, whereas recurrent passes
(`T=2/3/4`) can compose intermediate registers, pointers, DAG layers, and FSM states in latent space.

Families (all parametrically generated & 100% deterministically verified):
  1. var_track     : Sequential register/variable mutation chain (add/sub/xor/swap/mod/branch).
  2. pointer_chase : Conditional graph pointer-chasing with modular state accumulator.
  3. mod_dag       : Layered arithmetic/clamp/min/max/mod DAG evaluation.
  4. fsm_trace     : Deterministic finite-state machine trace with score & combo side effects.

License: MIT (100% original procedural Python).
"""
from __future__ import annotations

import json
import random
from typing import Any

VAR_NAMES = ["a", "b", "c", "d", "e", "f", "g", "h"]
NODE_NAMES = [f"N{i}" for i in range(16)]
STATE_NAMES = ["IDLE", "SCAN", "LOCK", "SURGE", "COOL", "SAFE"]
EVENT_NAMES = ["tick", "ping", "hit", "boost", "reset"]


def gen_var_track(rng: random.Random, idx: int, hops: int | None = None) -> dict[str, Any]:
    n_vars = rng.randint(4, 6)
    names = VAR_NAMES[:n_vars]
    n_hops = hops if hops is not None else rng.randint(5, 9)
    mod = rng.choice([97, 100, 101, 127, 256])

    state = {v: rng.randint(1, 25) for v in names}
    init_str = ", ".join(f"{v}={state[v]}" for v in names)
    steps: list[str] = []

    for step_i in range(1, n_hops + 1):
        op = rng.choice(["add", "sub", "mul_add", "xor", "swap", "cond_add"])
        x, y = rng.sample(names, 2)
        k = rng.randint(2, 11)
        if op == "add":
            state[x] = (state[x] + state[y] + k) % mod
            steps.append(f"{step_i}. {x} = ({x} + {y} + {k}) mod {mod}")
        elif op == "sub":
            state[x] = (state[x] - state[y] + k) % mod
            steps.append(f"{step_i}. {x} = ({x} - {y} + {k}) mod {mod}")
        elif op == "mul_add":
            c = rng.randint(2, 4)
            state[x] = (c * state[x] + state[y]) % mod
            steps.append(f"{step_i}. {x} = ({c}*{x} + {y}) mod {mod}")
        elif op == "xor":
            state[x] = (state[x] ^ state[y]) % mod
            steps.append(f"{step_i}. {x} = ({x} XOR {y}) mod {mod}")
        elif op == "swap":
            state[x], state[y] = state[y], state[x]
            steps.append(f"{step_i}. swap({x}, {y})")
        else:
            z = rng.choice([v for v in names if v != x])
            thresh = rng.randint(mod // 4, (3 * mod) // 4)
            if state[y] >= thresh:
                state[x] = (state[x] + state[z] + k) % mod
            else:
                state[x] = (state[x] - k) % mod
            steps.append(
                f"{step_i}. if {y} >= {thresh}: {x} = ({x} + {z} + {k}) mod {mod} "
                f"else: {x} = ({x} - {k}) mod {mod}"
            )

    query_vars = rng.sample(names, 2)
    ans = f"{query_vars[0]}={state[query_vars[0]]}, {query_vars[1]}={state[query_vars[1]]}"
    prompt = (
        f"Track the integer registers modulo {mod} (Python `%` semantics, always in 0..{mod - 1}).\n"
        f"Initial state: {init_str}\n"
        f"Operations:\n" + "\n".join(steps) + "\n\n"
        f"Output ONLY the final values of {query_vars[0]} and {query_vars[1]} in the exact format "
        f"`{query_vars[0]}=<int>, {query_vars[1]}=<int>` with no explanation."
    )
    return {
        "id": f"v3_smh_vartrack_{idx:04d}",
        "family": "var_track",
        "hops": n_hops,
        "prompt": prompt,
        "answer": ans,
        "mode": "direct",
        "license": "MIT",
        "meta": {"n_vars": n_vars, "hops": n_hops, "mod": mod, "final_state": state},
    }


def gen_pointer_chase(rng: random.Random, idx: int, hops: int | None = None) -> dict[str, Any]:
    n_nodes = rng.randint(7, 10)
    nodes = NODE_NAMES[:n_nodes]
    n_hops = hops if hops is not None else rng.randint(5, 8)
    mod = rng.choice([53, 64, 89, 100])

    table: dict[str, dict[str, Any]] = {}
    for nd in nodes:
        even_next = rng.choice([x for x in nodes if x != nd])
        odd_next = rng.choice([x for x in nodes if x != nd])
        val = rng.randint(1, 19)
        table[nd] = {"val": val, "even": even_next, "odd": odd_next}

    cur = rng.choice(nodes)
    acc = rng.randint(1, 15)
    start_cur, start_acc = cur, acc

    for _ in range(n_hops):
        entry = table[cur]
        acc = (acc + entry["val"]) % mod
        cur = entry["even"] if (acc % 2 == 0) else entry["odd"]

    lines = [
        f"  {nd}: val={table[nd]['val']}, even_next={table[nd]['even']}, odd_next={table[nd]['odd']}"
        for nd in nodes
    ]
    ans = f"node={cur}, acc={acc}"
    prompt = (
        f"Follow the pointer table for exactly {n_hops} steps.\n"
        f"At each step: first update `acc = (acc + table[node].val) mod {mod}`; "
        f"then move to `even_next` if the updated `acc` is even, else `odd_next`.\n"
        f"Start: node={start_cur}, acc={start_acc}\n"
        f"Table:\n" + "\n".join(lines) + "\n\n"
        f"Output ONLY the final state after step {n_hops} in the exact format "
        f"`node=<NAME>, acc=<int>` with no explanation."
    )
    return {
        "id": f"v3_smh_ptrchase_{idx:04d}",
        "family": "pointer_chase",
        "hops": n_hops,
        "prompt": prompt,
        "answer": ans,
        "mode": "direct",
        "license": "MIT",
        "meta": {"n_nodes": n_nodes, "hops": n_hops, "mod": mod},
    }


def gen_mod_dag(rng: random.Random, idx: int, layers: int | None = None) -> dict[str, Any]:
    n_layers = layers if layers is not None else rng.randint(3, 5)
    width = 3
    mod = rng.choice([73, 97, 100, 113])

    vals: dict[str, int] = {}
    in_names = [f"x{i}" for i in range(width)]
    for name in in_names:
        vals[name] = rng.randint(2, 20)

    prev_layer = list(in_names)
    eqs: list[str] = []
    for l_idx in range(1, n_layers + 1):
        cur_layer: list[str] = []
        n_nodes = 1 if l_idx == n_layers else width
        for j in range(n_nodes):
            nm = f"L{l_idx}_{j}" if n_nodes > 1 else "OUT"
            p1, p2 = rng.sample(prev_layer, 2)
            op = rng.choice(["lin", "diff", "max_add", "min_mul", "prod_shift"])
            k = rng.randint(1, 9)
            if op == "lin":
                c1, c2 = rng.randint(1, 3), rng.randint(1, 3)
                vals[nm] = (c1 * vals[p1] + c2 * vals[p2] + k) % mod
                eqs.append(f"  {nm} = ({c1}*{p1} + {c2}*{p2} + {k}) mod {mod}")
            elif op == "diff":
                vals[nm] = (abs(vals[p1] - vals[p2]) + k) % mod
                eqs.append(f"  {nm} = (|{p1} - {p2}| + {k}) mod {mod}")
            elif op == "max_add":
                vals[nm] = (max(vals[p1], vals[p2]) + k) % mod
                eqs.append(f"  {nm} = (max({p1}, {p2}) + {k}) mod {mod}")
            elif op == "min_mul":
                vals[nm] = (2 * min(vals[p1], vals[p2]) + k) % mod
                eqs.append(f"  {nm} = (2*min({p1}, {p2}) + {k}) mod {mod}")
            else:
                vals[nm] = (vals[p1] * vals[p2] + k) % mod
                eqs.append(f"  {nm} = ({p1} * {p2} + {k}) mod {mod}")
            cur_layer.append(nm)
        prev_layer = cur_layer

    ans = str(vals["OUT"])
    init_str = ", ".join(f"{k}={vals[k]}" for k in in_names)
    prompt = (
        f"Evaluate this modular arithmetic DAG (all `mod {mod}` in 0..{mod - 1}).\n"
        f"Inputs: {init_str}\n"
        f"Nodes:\n" + "\n".join(eqs) + "\n\n"
        f"Output ONLY the integer value of OUT with no explanation."
    )
    return {
        "id": f"v3_smh_moddag_{idx:04d}",
        "family": "mod_dag",
        "hops": n_layers,
        "prompt": prompt,
        "answer": ans,
        "mode": "direct",
        "license": "MIT",
        "meta": {"layers": n_layers, "mod": mod},
    }


def gen_fsm_trace(rng: random.Random, idx: int, hops: int | None = None) -> dict[str, Any]:
    n_states = rng.randint(4, 5)
    states = STATE_NAMES[:n_states]
    events = EVENT_NAMES[:4]
    n_hops = hops if hops is not None else rng.randint(6, 9)

    rules: dict[tuple[str, str], tuple[str, int, str]] = {}
    for st in states:
        for ev in events:
            nxt = rng.choice(states)
            delta = rng.randint(-4, 9)
            combo_op = rng.choice(["inc", "keep", "zero"])
            rules[(st, ev)] = (nxt, delta, combo_op)

    seq = [rng.choice(events) for _ in range(n_hops)]
    cur = states[0]
    score = 0
    combo = 1
    for ev in seq:
        nxt, delta, cop = rules[(cur, ev)]
        if delta > 0:
            score += delta * combo
        else:
            score += delta
        if cop == "inc":
            combo = min(combo + 1, 5)
        elif cop == "zero":
            combo = 1
        cur = nxt

    rule_lines = []
    for st in states:
        parts = []
        for ev in events:
            nxt, delta, cop = rules[(st, ev)]
            parts.append(f"{ev}->{nxt}({delta:+d},{cop})")
        rule_lines.append(f"  {st}: " + " | ".join(parts))

    ans = f"state={cur}, score={score}, combo={combo}"
    prompt = (
        f"Simulate this finite-state machine from start `state={states[0]}, score=0, combo=1`.\n"
        f"Rule format `event->next_state(delta, combo_op)`:\n"
        f"- If `delta > 0`, add `delta * combo` to `score`; else add `delta` to `score`.\n"
        f"- Then apply `combo_op`: `inc` sets `combo = min(combo + 1, 5)`, `keep` leaves `combo` unchanged, `zero` sets `combo = 1`.\n"
        f"- Then transition to `next_state`.\n"
        f"Transitions:\n" + "\n".join(rule_lines) + "\n"
        f"Event sequence ({n_hops} events): {', '.join(seq)}\n\n"
        f"Output ONLY the final state in the exact format "
        f"`state=<STATE>, score=<int>, combo=<int>` with no explanation."
    )
    return {
        "id": f"v3_smh_fsm_{idx:04d}",
        "family": "fsm_trace",
        "hops": n_hops,
        "prompt": prompt,
        "answer": ans,
        "mode": "direct",
        "license": "MIT",
        "meta": {"n_states": n_states, "hops": n_hops},
    }


def verify_silent_multihop(task: dict[str, Any], response: str) -> tuple[bool, str]:
    """Strict exact match on the normalized single-line answer."""
    got = " ".join((response or "").strip().strip("`").split())
    exp = " ".join(str(task["answer"]).strip().split())
    if got == exp:
        return True, "exact_match"
    # Accept final non-empty line if wrapped cleanly
    lines = [ln.strip().strip("`") for ln in (response or "").splitlines() if ln.strip()]
    if lines and " ".join(lines[-1].split()) == exp:
        return True, "final_line_match"
    return False, f"expected={exp!r} got={got[:120]!r}"


def to_direct_training_row(task: dict[str, Any]) -> dict[str, Any]:
    """Convert directly into a ready-to-train `loop_data_build.py` zero-CoT direct row."""
    return {
        "id": task["id"],
        "source": "v3_silent_multihop",
        "mode": "direct",
        "license": "MIT",
        "messages": [
            {"role": "user", "content": task["prompt"]},
            {"role": "assistant", "content": task["answer"]},
        ],
        "meta": task.get("meta", {}),
    }


def generate_batch(count: int = 240, seed: int = 20260301) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    gens = [gen_var_track, gen_pointer_chase, gen_mod_dag, gen_fsm_trace]
    items: list[dict[str, Any]] = []
    for i in range(count):
        fn = gens[i % len(gens)]
        items.append(fn(rng, i))
    return items


def self_test() -> None:
    items = generate_batch(count=24, seed=42)
    for item in items:
        ok, msg = verify_silent_multihop(item, item["answer"])
        assert ok, f"Gold failed on {item['id']}: {msg}"
        ok_bad, _ = verify_silent_multihop(item, "WRONG_ANSWER_999999")
        assert not ok_bad, f"Wrong answer unexpectedly passed on {item['id']}"
    print(f"[gen_silent_multihop] PASS ({len(items)} tasks verified, 4 families)")


if __name__ == "__main__":
    self_test()
