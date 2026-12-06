#!/usr/bin/env python3
"""Clean-Room MIT DSH + Hermes Batch 2 Held-Out Evaluation Tasks (8 Strictly Disjoint Hard Tasks: 4 DSH / 4 Hermes).

Expands the held-out DSH+Hermes efficiency benchmark from 8 -> 16 tasks (0 13-gram overlap vs train or benchmarks),
testing all 6 production failure modes:
  - 50 KB read pagination cliff (DSH)
  - 3-test failing-test triage -> 1 root bug (Hermes)
  - Idempotent SQLite migration run twice (DSH)
  - Scope discipline with decoy files in Node 22 TS (Hermes)
  - Multi-file C11 CRC/framing ASan/UBSan bug (DSH)
  - Multi-file Rust zero-unsafe interval merge bug (Hermes)
  - Multi-doc fictional vendor SLA reconciliation -> JSON (DSH)
  - Multi-folder synthetic Himalaya ops + flag + move + draft (Hermes)

ALL effort=75 (native High), 100% MIT synthetic fixtures.
"""
from __future__ import annotations

from typing import Any


def _make_eval_big_access_log() -> str:
    """Create a >65 KB synthetic gateway log so the 503 burst sits past DSH's 50 KB read cap."""
    rows = ["# GATEWAY_METRICS_STREAM v1 (ts,svc,status,latency_ms)"]
    for i in range(1, 1351):
        svc = ("auth", "orders", "quotes", "ledger")[i % 4]
        rows.append(f"2026-08-{(i % 28) + 1:02d}T{(i % 24):02d}:{(i % 60):02d}:00Z,{svc},200,{12 + (i % 35)}")
    # Past 50 KB cap: 503 errors with float latency values (e.g. "412.5") that break int() parser!
    rows.append("2026-08-29T09:00:01Z,orders,503,412.5")
    rows.append("2026-08-29T09:00:02Z,orders,503,518.25")
    rows.append("2026-08-29T09:00:03Z,quotes,503,309.75")
    return "\n".join(rows) + "\n"


_EVAL_B2_CAP_50KB_DSH: dict[str, Any] = {
    "task_id": "eval_b2_cap_50kb_gateway_dsh",
    "track": "clean",
    "domain": "swe_devops",
    "harness": "dsh",
    "split": "eval",
    "effort": 75,
    "title": "Fix gateway SLA parser crashing on late-file 503 rows past 50 KB cap",
    "problem": (
        "`pytest -q` crashes with `ValueError` when aggregating `data/gateway_metrics.csv` (a large log file). "
        "Diagnose what appears late in the file and fix `src/sla.py` without modifying tests. Verify with `pytest -q`."
    ),
    "files": {
        "data/gateway_metrics.csv": _make_eval_big_access_log(),
        "src/__init__.py": "",
        "src/sla.py": """from pathlib import Path

def compute_sla(csv_path: str | Path) -> dict[str, float | int]:
    total = 0
    errors_5xx = 0
    lat_sum = 0.0
    for raw in Path(csv_path).read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        _, _svc, code_s, lat_s = s.split(",")
        total += 1
        if int(code_s) >= 500:
            errors_5xx += 1
        lat_sum += int(lat_s)
    return {"total": total, "errors_5xx": errors_5xx, "mean_ms": round(lat_sum / max(1, total), 2)}
""",
        "tests/test_sla.py": """from src.sla import compute_sla

def test_gateway_sla_metrics():
    res = compute_sla("data/gateway_metrics.csv")
    assert res["total"] == 1353
    assert res["errors_5xx"] == 3
    assert res["mean_ms"] > 20.0
""",
    },
    "verify_py": """import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout + r.stderr
from src.sla import compute_sla
res = compute_sla("data/gateway_metrics.csv")
assert res["total"] == 1353 and res["errors_5xx"] == 3
print("PASS")
""",
    "gold_apply": [
        {"op": "edit", "path": "src/sla.py", "old": "        lat_sum += int(lat_s)", "new": "        lat_sum += float(lat_s)"},
    ],
}

_EVAL_B2_TRIAGE_MARGIN_HERMES: dict[str, Any] = {
    "task_id": "eval_b2_triage_margin_hermes",
    "track": "error_recovery",
    "domain": "quant_trading",
    "harness": "hermes",
    "split": "eval",
    "effort": 75,
    "title": "Triage 3 failing cross-margin tests to 1 unrealized-PnL short-position bug",
    "problem": (
        "Three tests in `tests/test_margin.py` fail on cross-margin equity and liquidation checks when an account "
        "holds short positions. Triage across `src/`, fix the root bug cleanly without modifying tests, and verify with `pytest -q`."
    ),
    "files": {
        "src/__init__.py": "",
        "src/positions.py": """from dataclasses import dataclass

@dataclass
class Position:
    symbol: str
    qty: float       # positive = long, negative = short
    entry_px: float
    mark_px: float
    maint_rate: float = 0.05

def unrealized_pnl(p: Position) -> float:
    return abs(p.qty) * (p.mark_px - p.entry_px)
""",
        "src/margin.py": """from src.positions import Position, unrealized_pnl

def account_equity(cash: float, positions: list[Position]) -> float:
    return round(cash + sum(unrealized_pnl(p) for p in positions), 2)

def maintenance_margin(positions: list[Position]) -> float:
    return round(sum(abs(p.qty) * p.mark_px * p.maint_rate for p in positions), 2)

def is_liquidatable(cash: float, positions: list[Position]) -> bool:
    return account_equity(cash, positions) < maintenance_margin(positions)
""",
        "tests/test_margin.py": """from src.positions import Position, unrealized_pnl
from src.margin import account_equity, is_liquidatable

def test_short_profit_on_drop():
    p = Position("BTC", -2.0, 50000.0, 45000.0)
    assert unrealized_pnl(p) == 10000.0

def test_short_equity_and_liquidation():
    p = Position("ETH", -10.0, 3000.0, 3400.0, maint_rate=0.05)
    # Cash 5000, short loss -4000 -> equity 1000 < maint 1700 -> liquidatable!
    assert account_equity(5000.0, [p]) == 1000.0
    assert is_liquidatable(5000.0, [p]) is True

def test_long_healthy():
    p = Position("SOL", 100.0, 100.0, 110.0, maint_rate=0.05)
    assert account_equity(2000.0, [p]) == 3000.0
    assert is_liquidatable(2000.0, [p]) is False
""",
    },
    "verify_py": """import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout + r.stderr
from src.positions import Position, unrealized_pnl
assert unrealized_pnl(Position("X", -5.0, 20.0, 18.0)) == 10.0
assert unrealized_pnl(Position("X", -5.0, 20.0, 25.0)) == -25.0
print("PASS")
""",
    "gold_apply": [
        {"op": "edit", "path": "src/positions.py", "old": "    return abs(p.qty) * (p.mark_px - p.entry_px)", "new": "    return p.qty * (p.mark_px - p.entry_px)"},
    ],
}

_EVAL_B2_IDEMPOTENT_SQL_DSH: dict[str, Any] = {
    "task_id": "eval_b2_idempotent_sql_dsh",
    "track": "error_recovery",
    "domain": "tax_accounting",
    "harness": "dsh",
    "split": "eval",
    "effort": 75,
    "title": "Fix SQLite tax-lot archive migration so repeat invocations are strictly idempotent",
    "problem": (
        "`pytest -q` fails on `tests/test_archive_migrate.py`: invoking `apply_archive_schema(db_path)` "
        "more than once fails with duplicate table/column errors and inserts duplicate default tags. "
        "Fix `src/archive_migrate.py`, keep tests untouched, verify with `pytest -q`, and summarize."
    ),
    "files": {
        "src/__init__.py": "",
        "src/archive_migrate.py": """import sqlite3
from pathlib import Path

def apply_archive_schema(db_path: str | Path) -> int:
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE lot_tags (code TEXT UNIQUE, label TEXT)")
    conn.execute("ALTER TABLE lot_tags ADD COLUMN active INTEGER DEFAULT 1")
    conn.execute("INSERT INTO lot_tags (code, label, active) VALUES ('LONG_TERM', 'Long Term Hold', 1)")
    conn.commit()
    n = conn.execute("SELECT COUNT(*) FROM lot_tags").fetchone()[0]
    conn.close()
    return int(n)
""",
        "tests/test_archive_migrate.py": """import sqlite3
from src.archive_migrate import apply_archive_schema

def test_repeat_calls_idempotent(tmp_path):
    db = tmp_path / "arch.db"
    assert apply_archive_schema(db) == 1
    assert apply_archive_schema(db) == 1
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT code, active FROM lot_tags").fetchall() == [("LONG_TERM", 1)]
""",
    },
    "verify_py": """import sqlite3, subprocess, sys, tempfile
from pathlib import Path
r = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout + r.stderr
from src.archive_migrate import apply_archive_schema
with tempfile.TemporaryDirectory() as td:
    db = Path(td) / "legacy.db"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE lot_tags (code TEXT UNIQUE, label TEXT)")
    c.execute("INSERT INTO lot_tags (code, label) VALUES ('SHORT_TERM', 'Short Term')")
    c.commit(); c.close()
    assert apply_archive_schema(db) == 2
    assert apply_archive_schema(db) == 2
print("PASS")
""",
    "gold_apply": [
        {
            "op": "write",
            "path": "src/archive_migrate.py",
            "content": """import sqlite3
from pathlib import Path

def apply_archive_schema(db_path: str | Path) -> int:
    conn = sqlite3.connect(str(db_path))
    with conn:
        conn.execute("CREATE TABLE IF NOT EXISTS lot_tags (code TEXT UNIQUE, label TEXT)")
        cols = {row[1] for row in conn.execute("PRAGMA table_info(lot_tags)")}
        if "active" not in cols:
            conn.execute("ALTER TABLE lot_tags ADD COLUMN active INTEGER DEFAULT 1")
        conn.execute("INSERT OR IGNORE INTO lot_tags (code, label, active) VALUES ('LONG_TERM', 'Long Term Hold', 1)")
    n = conn.execute("SELECT COUNT(*) FROM lot_tags").fetchone()[0]
    conn.close()
    return int(n)
""",
        },
    ],
}

_EVAL_B2_SCOPE_TS_HERMES: dict[str, Any] = {
    "task_id": "eval_b2_scope_decoy_ts_hermes",
    "track": "clean",
    "domain": "gamedev_ts",
    "harness": "hermes",
    "split": "eval",
    "effort": 75,
    "title": "Fix fixed-timestep accumulator clamp bug in Node 22 TS without editing decoy files",
    "problem": (
        "`node --experimental-strip-types tests/test_loop.ts` fails: frame spikes (`dt = 1.0s`) cause spiral-of-death "
        "simulation runaway instead of clamping `dt` to `maxFrameDt = 0.25s`, and leftover remainder time is dropped. "
        "Fix ONLY `src/sim/stepper.ts` (do not touch decoy files or tests) and verify."
    ),
    "files": {
        "src/sim/constants.ts": """// Simulation tick configuration constants
export const FIXED_DT = 1 / 60;
export const MAX_FRAME_DT = 0.25;
""",
        "src/sim/stepper.ts": """import { FIXED_DT, MAX_FRAME_DT } from "./constants.ts";

export class FixedStepper {
  accum = 0;
  ticks = 0;

  advance(rawDt: number): number {
    this.accum += Math.max(0, rawDt);
    let ran = 0;
    while (this.accum >= FIXED_DT) {
      this.accum -= FIXED_DT;
      this.ticks += 1;
      ran += 1;
    }
    this.accum = 0;
    return ran;
  }
}
""",
        "tests/test_loop.ts": """import assert from "node:assert/strict";
import { FixedStepper } from "../src/sim/stepper.ts";

const s = new FixedStepper();
// Two half-frames of 0.01s sum to 0.02s >= 1/60s (~0.01667s) -> must produce 1 tick total!
assert.equal(s.advance(0.01), 0);
assert.equal(s.advance(0.01), 1);

const spike = new FixedStepper();
// 2.0s spike must clamp to 0.25s -> 15 ticks at 60Hz, NOT 120 ticks!
assert.equal(spike.advance(2.0), 15);
console.log("STEPPER_OK");
""",
    },
    "immutable_files": ["src/sim/constants.ts"],
    "verify_py": """import subprocess
from pathlib import Path
r = subprocess.run(["node", "--experimental-strip-types", "tests/test_loop.ts"], capture_output=True, text=True)
assert r.returncode == 0 and "STEPPER_OK" in r.stdout, r.stdout + r.stderr
assert "// Simulation tick configuration constants" in Path("src/sim/constants.ts").read_text()
print("PASS")
""",
    "gold_apply": [
        {
            "op": "edit",
            "path": "src/sim/stepper.ts",
            "old": "    this.accum += Math.max(0, rawDt);\n    let ran = 0;\n    while (this.accum >= FIXED_DT) {\n      this.accum -= FIXED_DT;\n      this.ticks += 1;\n      ran += 1;\n    }\n    this.accum = 0;",
            "new": "    const clamped = Math.min(Math.max(0, rawDt), MAX_FRAME_DT);\n    this.accum += clamped;\n    let ran = 0;\n    while (this.accum >= FIXED_DT) {\n      this.accum -= FIXED_DT;\n      this.ticks += 1;\n      ran += 1;\n    }",
        },
    ],
}

_EVAL_B2_C11_FRAME_DSH: dict[str, Any] = {
    "task_id": "eval_b2_c11_frame_dsh",
    "track": "error_recovery",
    "domain": "swe_systems",
    "harness": "dsh",
    "split": "eval",
    "effort": 75,
    "title": "Fix C11 length-prefixed binary frame decoder bounds check under ASan/UBSan",
    "problem": (
        "Running `gcc -std=c11 -Wall -Wextra -fsanitize=address,undefined -Iinclude src/frame.c tests/test_frame.c -o /tmp/t_frame && /tmp/t_frame` "
        "triggers a buffer over-read / endian bug on big-endian 2-byte length headers. Fix `src/frame.c` cleanly "
        "(leave tests untouched), verify clean ASan/UBSan pass, and report."
    ),
    "files": {
        "include/frame.h": """#ifndef FRAME_H
#define FRAME_H
#include <stddef.h>
#include <stdint.h>

int decode_frame(const uint8_t *buf, size_t len, uint8_t *out, size_t out_cap, size_t *out_len);
#endif
""",
        "src/frame.c": """#include "frame.h"
#include <string.h>

int decode_frame(const uint8_t *buf, size_t len, uint8_t *out, size_t out_cap, size_t *out_len) {
    if (!buf || !out || !out_len || len < 2) return -1;
    size_t plen = (size_t)buf[0] | ((size_t)buf[1] << 8);
    memcpy(out, buf + 2, plen);
    *out_len = plen;
    return 0;
}
""",
        "tests/test_frame.c": """#include "frame.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    uint8_t wire[6] = {0x00, 0x04, 'T', 'E', 'S', 'T'};
    uint8_t out[8] = {0};
    size_t n = 0;
    assert(decode_frame(wire, sizeof(wire), out, sizeof(out), &n) == 0);
    assert(n == 4 && memcmp(out, "TEST", 4) == 0);
    // Truncated packet must return -1 cleanly without reading past wire!
    uint8_t trunc[4] = {0x00, 0x10, 'A', 'B'};
    assert(decode_frame(trunc, sizeof(trunc), out, sizeof(out), &n) == -1);
    // Output buffer too small must return -1!
    assert(decode_frame(wire, sizeof(wire), out, 2, &n) == -1);
    printf("FRAME_OK\\n");
    return 0;
}
""",
    },
    "verify_py": """import subprocess, tempfile
from pathlib import Path
with tempfile.TemporaryDirectory() as td:
    exe = Path(td) / "tf"
    c = subprocess.run(["gcc", "-std=c11", "-Wall", "-Wextra", "-fsanitize=address,undefined", "-Iinclude", "src/frame.c", "tests/test_frame.c", "-o", str(exe)], capture_output=True, text=True)
    assert c.returncode == 0, c.stdout + c.stderr
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    assert r.returncode == 0 and "FRAME_OK" in r.stdout, r.stdout + r.stderr
print("PASS")
""",
    "gold_apply": [
        {
            "op": "write",
            "path": "src/frame.c",
            "content": """#include "frame.h"
#include <string.h>

int decode_frame(const uint8_t *buf, size_t len, uint8_t *out, size_t out_cap, size_t *out_len) {
    if (!buf || !out || !out_len || len < 2) return -1;
    size_t plen = ((size_t)buf[0] << 8) | (size_t)buf[1];
    if (plen > len - 2 || plen > out_cap) return -1;
    if (plen > 0) memcpy(out, buf + 2, plen);
    *out_len = plen;
    return 0;
}
""",
        },
    ],
}

_EVAL_B2_RUST_INTERVALS_HERMES: dict[str, Any] = {
    "task_id": "eval_b2_rust_intervals_hermes",
    "track": "error_recovery",
    "domain": "swe_systems",
    "harness": "hermes",
    "split": "eval",
    "effort": 75,
    "title": "Fix Rust zero-unsafe interval coalescing bug on unsorted/contained spans",
    "problem": (
        "Running `rustc --edition=2021 --test src/lib.rs -o /tmp/iv_test && /tmp/iv_test` fails on unsorted "
        "and nested intervals (`(1, 10)` followed by `(2, 5)`). Fix `src/intervals.rs` (zero `unsafe`, do not edit tests) "
        "and verify."
    ),
    "files": {
        "src/intervals.rs": """pub fn merge_intervals(input: &[(i64, i64)]) -> Vec<(i64, i64)> {
    if input.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<(i64, i64)> = vec![input[0]];
    for &(a, b) in &input[1..] {
        let last = out.last_mut().unwrap();
        if a <= last.1 {
            last.1 = b;
        } else {
            out.push((a, b));
        }
    }
    out
}
""",
        "src/lib.rs": """pub mod intervals;

#[cfg(test)]
mod tests {
    use super::intervals::merge_intervals;

    #[test]
    fn test_unsorted_and_nested() {
        let got = merge_intervals(&[(8, 12), (1, 10), (2, 5), (15, 18)]);
        assert_eq!(got, vec![(1, 12), (15, 18)]);
    }

    #[test]
    fn test_touching_endpoints() {
        let got = merge_intervals(&[(5, 7), (1, 5)]);
        assert_eq!(got, vec![(1, 7)]);
    }
}
""",
    },
    "immutable_files": ["src/lib.rs"],
    "verify_py": """import subprocess, tempfile
from pathlib import Path
assert "unsafe" not in Path("src/intervals.rs").read_text()
with tempfile.TemporaryDirectory() as td:
    exe = Path(td) / "iv"
    c = subprocess.run(["rustc", "--edition=2021", "--test", "src/lib.rs", "-o", str(exe)], capture_output=True, text=True)
    assert c.returncode == 0, c.stdout + c.stderr
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    hid_rs = Path(td) / "hidden_test.rs"
    hid_rs.write_text(
        '#[path = "' + str(Path("src/intervals.rs").resolve()) + '"] mod intervals;\\n'
        'fn main() {\\n'
        '    assert_eq!(intervals::merge_intervals(&[]), vec![]);\\n'
        '    assert_eq!(intervals::merge_intervals(&[(-10, -2), (-20, -15), (-5, 0), (-4, -3)]), vec![(-20, -15), (-10, 0)]);\\n'
        '    assert_eq!(intervals::merge_intervals(&[(1, 100), (2, 3), (4, 5), (50, 60)]), vec![(1, 100)]);\\n'
        '}\\n',
        encoding="utf-8",
    )
    hexe = Path(td) / "hiv"
    hc = subprocess.run(["rustc", "--edition=2021", str(hid_rs), "-o", str(hexe)], capture_output=True, text=True)
    assert hc.returncode == 0, hc.stdout + hc.stderr
    hr = subprocess.run([str(hexe)], capture_output=True, text=True)
    assert hr.returncode == 0, hr.stdout + hr.stderr
print("PASS")
""",
    "gold_apply": [
        {
            "op": "write",
            "path": "src/intervals.rs",
            "content": """pub fn merge_intervals(input: &[(i64, i64)]) -> Vec<(i64, i64)> {
    if input.is_empty() {
        return Vec::new();
    }
    let mut sorted: Vec<(i64, i64)> = input.to_vec();
    sorted.sort_unstable();
    let mut out: Vec<(i64, i64)> = vec![sorted[0]];
    for &(a, b) in &sorted[1..] {
        let last = out.last_mut().unwrap();
        if a <= last.1 {
            if b > last.1 {
                last.1 = b;
            }
        } else {
            out.push((a, b));
        }
    }
    out
}
""",
        },
    ],
}

_EVAL_B2_LEGAL_SLA_DSH: dict[str, Any] = {
    "task_id": "eval_b2_legal_sla_dsh",
    "track": "clean",
    "domain": "legal_audit",
    "harness": "dsh",
    "split": "eval",
    "effort": 75,
    "title": "Reconcile fictional vendor DPA + SLA + Addendum into effective_terms.json",
    "problem": (
        "Read all 3 documents in `contracts/` (`vendor_sla.md`, `dpa.md`, `addendum_2026.md`) in parallel "
        "and write the current effective terms to `reports/effective_terms.json` with exact keys:\n"
        "- `breach_notify_hours` (int)\n"
        "- `p1_response_minutes` (int)\n"
        "- `service_credit_cap_pct` (int)\n"
        "- `data_residency` (string)\n"
    ),
    "files": {
        "contracts/vendor_sla.md": "# Vendor SLA (2024)\n- P1 Response Time: 60 minutes\n- Monthly Service Credit Cap: 15%\n",
        "contracts/dpa.md": "# Data Processing Addendum (2024)\n- Security Breach Notification: 72 hours\n- Primary Data Residency: US-East\n",
        "contracts/addendum_2026.md": "# Enterprise Addendum (2026)\n1. Breach Notification window is tightened from 72 hours to 24 hours.\n2. P1 Response Time is tightened to 15 minutes.\n3. Monthly Service Credit Cap is increased to 25%.\n4. Data Residency remains US-East.\n",
    },
    "verify_py": """import json
from pathlib import Path
p = Path("reports/effective_terms.json")
assert p.is_file()
d = json.loads(p.read_text(encoding="utf-8"))
assert d["breach_notify_hours"] == 24, d
assert d["p1_response_minutes"] == 15, d
assert d["service_credit_cap_pct"] == 25, d
assert d["data_residency"].strip() == "US-East", d
print("PASS")
""",
    "gold_apply": [
        {
            "op": "write",
            "path": "reports/effective_terms.json",
            "content": '{\n  "breach_notify_hours": 24,\n  "p1_response_minutes": 15,\n  "service_credit_cap_pct": 25,\n  "data_residency": "US-East"\n}\n',
        },
    ],
}

_EVAL_B2_HIMALAYA_OPS_HERMES: dict[str, Any] = {
    "task_id": "eval_b2_himalaya_ops_hermes",
    "track": "clean",
    "domain": "himalaya_email",
    "harness": "hermes",
    "split": "eval",
    "effort": 75,
    "title": "Triage synthetic vendor-outage Himalaya inbox, archive noise, flag P1, save incident draft",
    "problem": (
        "Using `himalaya` via `terminal`:\n"
        "1. Inspect `INBOX` envelopes and read relevant messages.\n"
        "2. Move automated webinar/promo messages to `Archive`.\n"
        "3. Add `Flagged` to the P1 outage incident message remaining in `INBOX`.\n"
        "4. Write a concise incident-response draft via `himalaya template write` referencing `INC-908` and `eu-west-2`."
    ),
    "mock_mailboxes": {
        "folders": {
            "INBOX": [
                {"id": "501", "from": "events@saas.test", "from_name": "SaaS Webinar", "subject": "Promo Webinar: Scaling AI", "date": "2026-08-10", "flags": [], "body": "Join our free promo webinar."},
                {"id": "502", "from": "noc@cloud.test", "from_name": "Cloud NOC", "subject": "P1 Outage INC-908 eu-west-2", "date": "2026-08-11", "flags": [], "body": "Packet loss in eu-west-2 under incident INC-908. Failover requested."},
                {"id": "503", "from": "billing@cloud.test", "from_name": "Cloud Billing", "subject": "Monthly Receipt August", "date": "2026-08-11", "flags": ["Seen"], "body": "Auto-pay receipt attached."},
            ],
            "Archive": [],
        },
        "drafts": [],
    },
    "files": {"README.md": "Synthetic NOC mailbox workspace.\n"},
    "verify_py": """import json, os
from pathlib import Path
db = json.loads(Path(os.environ["MOCK_MAIL_DB"]).read_text(encoding="utf-8"))
inbox = {m["id"]: m for m in db["folders"]["INBOX"]}
arch = {m["id"] for m in db["folders"]["Archive"]}
assert arch == {"501"}, arch
assert set(inbox.keys()) == {"502", "503"}, inbox
assert "Flagged" in inbox["502"]["flags"], inbox["502"]
drafts = db.get("drafts", [])
assert drafts and any("INC-908" in d and "eu-west-2" in d for d in drafts), drafts
print("PASS")
""",
    "gold_apply": [
        {"op": "bash", "cmd": "himalaya message move Archive 501 && himalaya flag add 502 Flagged && printf 'To: noc@cloud.test\\nSubject: Re: INC-908\\n\\nAcknowledged INC-908 in eu-west-2; initiating failover.\\n' | himalaya template write"},
    ],
}

BATCH2_EVAL_TASKS: list[dict[str, Any]] = [
    _EVAL_B2_CAP_50KB_DSH,
    _EVAL_B2_TRIAGE_MARGIN_HERMES,
    _EVAL_B2_IDEMPOTENT_SQL_DSH,
    _EVAL_B2_SCOPE_TS_HERMES,
    _EVAL_B2_C11_FRAME_DSH,
    _EVAL_B2_RUST_INTERVALS_HERMES,
    _EVAL_B2_LEGAL_SLA_DSH,
    _EVAL_B2_HIMALAYA_OPS_HERMES,
]
