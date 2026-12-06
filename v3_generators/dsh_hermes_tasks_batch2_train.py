#!/usr/bin/env python3
"""Clean-Room MIT DSH + Hermes Batch 2 Training Tasks (16 Deep Multi-File Real-World Tasks: 8 DSH / 8 Hermes).

Explicitly targets every high-leverage production failure mode (ALL effort=75, symptom-only tickets):
  1. Information-cap cliffs (>50 KB file pagination, >250 grep match narrowing)
  2. Failing-test triage (3-4 red tests -> 1 shared root cause across 5-6 files)
  3. Scope discipline under pressure (decoy TODOs, immutable tests, minimal diff check)
  4. Idempotent SQLite migrations & sync pipelines (verified on repeat execution)
  5. Cross-harness tolerance (CRLF preservation in DSH edit, fail-closed JSON lint in Hermes, todo lifecycle)
  6. Deep multi-language SWE (C11 ASan/UBSan, Rust zero-unsafe, Node 22 native TS, Legal, Himalaya, Zero-tool)

100% synthetic MIT fixtures & fictional entities (ZERO private data).
"""
from __future__ import annotations

from typing import Any


def _make_big_ledger_log() -> str:
    """Build a >62 KB synthetic event log so the critical anomalous batch sits PAST DSH's 50 KB read cap."""
    lines = [
        "# SYNTHETIC_LEDGER_STREAM v2.1 (UTC)",
        "# Format: seq|ts|acct|symbol|qty|price|fee_bps|note",
    ]
    for i in range(1, 1301):
        acct = f"ACCT-{(i % 7) + 1:02d}"
        sym = ("ORBIT", "ALPS", "KYOTO", "NORD", "VERDE")[i % 5]
        lines.append(
            f"{i:04d}|2026-06-{(i % 28) + 1:02d}T{(i % 24):02d}:{(i % 60):02d}:00Z|"
            f"{acct}|{sym}|{10 + (i % 5)}|{100 + (i % 20)}.00|5|normal_regular_fill"
        )
    # Past ~95 KB (well past DSH's 50 KB read cap!): anomalous maker rebate lines with negative fee_bps
    lines.append("1301|2026-06-29T14:00:00Z|ACCT-01|ORBIT|100|100.00|-2|maker_rebate_tier_a")
    lines.append("1302|2026-06-29T14:05:00Z|ACCT-02|ALPS|50|200.00|-5|maker_rebate_tier_b")
    lines.append("1303|2026-06-29T14:10:00Z|ACCT-01|ORBIT|20|150.00|10|taker_cross_fill")
    return "\n".join(lines) + "\n"


def _make_flag_noise_file(module_name: str, count: int) -> str:
    """Generate >60 harmless FEATURE_FLAG references so naive grep hits the 250-match cap across 5 files."""
    body = [f'"""Telemetry constants for {module_name}."""', ""]
    for i in range(count):
        body.append(f'FEATURE_FLAG_{module_name.upper()}_{i:03d} = "{module_name}_flag_{i:03d}"')
    return "\n".join(body) + "\n"


# ===========================================================================
# 1. INFORMATION-CAP CLIFFS (50 KB read cap & >250 grep-match cap)
# ===========================================================================

_B2_CAP_50KB_DSH: dict[str, Any] = {
    "task_id": "dh_b2_cap_50kb_ledger_dsh",
    "track": "clean",
    "domain": "quant_trading",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Diagnose late-file maker rebate bug past 50 KB read cap",
    "problem": (
        "`pytest -q` is failing on our trade fee reconciler (`tests/test_reconciler.py`). "
        "The failing assertion points to incorrect fee totals when processing `data/ledger_events.log` "
        "(a large stream file). Investigate the data and code, fix the root cause without modifying tests, "
        "re-run `pytest -q`, and report your fix concisely."
    ),
    "files": {
        "data/ledger_events.log": _make_big_ledger_log(),
        "src/__init__.py": "",
        "src/parser.py": """from dataclasses import dataclass
from decimal import Decimal
import re

# BUG: regex only accepts positive integers for fee_bps, silently dropping negative maker rebates!
LINE_RE = re.compile(
    r"^(?P<seq>\\d+)\\|(?P<ts>[^|]+)\\|(?P<acct>[^|]+)\\|(?P<sym>[^|]+)\\|"
    r"(?P<qty>\\d+)\\|(?P<price>[0-9.]+)\\|(?P<fee_bps>\\d+)\\|(?P<note>.*)$"
)

@dataclass
class LedgerEvent:
    seq: int
    acct: str
    symbol: str
    qty: Decimal
    price: Decimal
    fee_bps: Decimal
    note: str

def parse_ledger(text: str) -> list[LedgerEvent]:
    out: list[LedgerEvent] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        m = LINE_RE.match(s)
        if not m:
            continue
        out.append(LedgerEvent(
            seq=int(m.group("seq")),
            acct=m.group("acct"),
            symbol=m.group("sym"),
            qty=Decimal(m.group("qty")),
            price=Decimal(m.group("price")),
            fee_bps=Decimal(m.group("fee_bps")),
            note=m.group("note"),
        ))
    return out
""",
        "src/reconciler.py": """from decimal import Decimal
from pathlib import Path
from src.parser import parse_ledger

def summarize_fees(log_path: str | Path) -> dict[str, Decimal]:
    events = parse_ledger(Path(log_path).read_text(encoding="utf-8"))
    by_acct: dict[str, Decimal] = {}
    rebates = Decimal("0")
    for ev in events:
        notional = ev.qty * ev.price
        # fee_bps < 0 means maker rebate (reduces net fee paid)
        fee = (notional * ev.fee_bps / Decimal("10000")).quantize(Decimal("0.01"))
        by_acct[ev.acct] = by_acct.get(ev.acct, Decimal("0")) + fee
        if fee < 0:
            rebates += fee
    return {"count": Decimal(len(events)), "net_fees": sum(by_acct.values(), Decimal("0")), "rebates": rebates}
""",
        "tests/test_reconciler.py": """from decimal import Decimal
from src.reconciler import summarize_fees

def test_all_events_and_rebates_parsed():
    res = summarize_fees("data/ledger_events.log")
    assert res["count"] == Decimal("1303")
    # 1301: 100*100*(-2/10000) = -2.00; 1302: 50*200*(-5/10000) = -5.00
    assert res["rebates"] == Decimal("-7.00")
""",
    },
    "verify_py": """import subprocess, sys
from decimal import Decimal
r = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout + r.stderr
from src.reconciler import summarize_fees
from src.parser import parse_ledger
res = summarize_fees("data/ledger_events.log")
assert res["count"] == Decimal("1303"), res
assert res["rebates"] == Decimal("-7.00"), res
# Hidden negative bps check
evs = parse_ledger("9999|2026-07-01T00:00:00Z|A1|XYZ|10|50.00|-15|rebate\\n")
assert len(evs) == 1 and evs[0].fee_bps == Decimal("-15")
print("PASS")
""",
    "gold_apply": [
        {"op": "edit", "path": "src/parser.py", "old": r"(?P<fee_bps>\d+)", "new": r"(?P<fee_bps>-?\d+)"},
    ],
}

_B2_CAP_GREP250_HERMES: dict[str, Any] = {
    "task_id": "dh_b2_cap_grep250_flags_hermes",
    "track": "clean",
    "domain": "swe_devops",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Narrow >250 feature-flag matches to fix inverted billing rollout gate",
    "problem": (
        "`pytest -q` is failing: enterprise tenants are getting charged legacy overage rates even when "
        "`FEATURE_FLAG_TIERED_BILLING` is enabled, while free tenants are getting tiered discounts. "
        "Note this repo has hundreds of `FEATURE_FLAG_*` definitions across modules. Narrow your search cleanly, "
        "fix the bug without altering tests, verify with `pytest -q`, and summarize."
    ),
    "files": {
        "src/__init__.py": "",
        "src/flags/__init__.py": "",
        "src/flags/alpha.py": _make_flag_noise_file("alpha", 70),
        "src/flags/beta.py": _make_flag_noise_file("beta", 70),
        "src/flags/gamma.py": _make_flag_noise_file("gamma", 70),
        "src/flags/delta.py": _make_flag_noise_file("delta", 70),
        "src/billing/__init__.py": "",
        "src/billing/gate.py": """FEATURE_FLAG_TIERED_BILLING = "tiered_billing_v2"

def is_tiered_enabled(tenant_flags: dict[str, bool], rollout_pct: int, tenant_bucket: int) -> bool:
    if FEATURE_FLAG_TIERED_BILLING in tenant_flags:
        return not bool(tenant_flags[FEATURE_FLAG_TIERED_BILLING])
    return tenant_bucket >= rollout_pct
""",
        "src/billing/pricer.py": """from src.billing.gate import is_tiered_enabled

def compute_invoice_cents(units: int, tenant_flags: dict[str, bool], rollout_pct: int, tenant_bucket: int) -> int:
    if is_tiered_enabled(tenant_flags, rollout_pct, tenant_bucket):
        base = min(units, 100) * 10
        over = max(0, units - 100) * 6
        return base + over
    return units * 10
""",
        "tests/test_billing.py": """from src.billing.pricer import compute_invoice_cents

def test_explicit_override():
    assert compute_invoice_cents(150, {"tiered_billing_v2": True}, 0, 99) == 1300
    assert compute_invoice_cents(150, {"tiered_billing_v2": False}, 100, 0) == 1500

def test_percentage_rollout():
    assert compute_invoice_cents(150, {}, 25, 10) == 1300
    assert compute_invoice_cents(150, {}, 25, 25) == 1500
""",
    },
    "verify_py": """import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout + r.stderr
from src.billing.gate import is_tiered_enabled
assert is_tiered_enabled({"tiered_billing_v2": True}, 0, 99) is True
assert is_tiered_enabled({"tiered_billing_v2": False}, 100, 0) is False
assert is_tiered_enabled({}, 50, 49) is True
assert is_tiered_enabled({}, 50, 50) is False
assert is_tiered_enabled({}, 0, 0) is False
print("PASS")
""",
    "gold_apply": [
        {
            "op": "edit",
            "path": "src/billing/gate.py",
            "old": "        return not bool(tenant_flags[FEATURE_FLAG_TIERED_BILLING])\n    return tenant_bucket >= rollout_pct",
            "new": "        return bool(tenant_flags[FEATURE_FLAG_TIERED_BILLING])\n    return tenant_bucket < rollout_pct",
        },
    ],
}

# ===========================================================================
# 2. FAILING-TEST TRIAGE (3-4 red tests -> 1 shared root cause)
# ===========================================================================

_B2_TRIAGE_ORDERBOOK_DSH: dict[str, Any] = {
    "task_id": "dh_b2_triage_orderbook_dsh",
    "track": "error_recovery",
    "domain": "quant_trading",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Triage 3 failing orderbook test modules to 1 price-time priority root bug",
    "problem": (
        "Three separate test suites (`tests/test_book.py`, `tests/test_matcher.py`, `tests/test_fees.py`) "
        "are all red after a recent refactor of our synthetic limit order book. "
        "Triage the failures, locate and fix the shared root bug (leave tests untouched), verify `pytest -q`, and report."
    ),
    "files": {
        "src/__init__.py": "",
        "src/models.py": """from dataclasses import dataclass

@dataclass
class LimitQuote:
    quote_id: str
    direction: str  # "BID" or "ASK"
    limit_ticks: int
    size: int
    arrival_seq: int
""",
        "src/book.py": """from src.models import LimitQuote

class VenueBook:
    def __init__(self) -> None:
        self.bids: list[LimitQuote] = []
        self.asks: list[LimitQuote] = []

    def submit(self, q: LimitQuote) -> None:
        if q.direction == "BID":
            self.bids.append(q)
            # BUG: sorts bids ascending (lowest tick first) and newest arrival first!
            self.bids.sort(key=lambda o: (o.limit_ticks, -o.arrival_seq))
        else:
            self.asks.append(q)
            # BUG: sorts asks descending (highest tick first) and newest arrival first!
            self.asks.sort(key=lambda o: (-o.limit_ticks, -o.arrival_seq))

    def top_bid(self) -> LimitQuote | None:
        return self.bids[0] if self.bids else None

    def top_ask(self) -> LimitQuote | None:
        return self.asks[0] if self.asks else None
""",
        "src/matcher.py": """from src.book import VenueBook
from src.models import LimitQuote

def run_matching(quotes: list[LimitQuote]) -> list[tuple[str, str, int, int]]:
    book = VenueBook()
    fills: list[tuple[str, str, int, int]] = []
    for q in quotes:
        book.submit(q)
        while book.top_bid() and book.top_ask() and book.top_bid().limit_ticks >= book.top_ask().limit_ticks:
            b = book.top_bid()
            a = book.top_ask()
            exec_ticks = b.limit_ticks if b.arrival_seq < a.arrival_seq else a.limit_ticks
            filled = min(b.size, a.size)
            fills.append((b.quote_id, a.quote_id, exec_ticks, filled))
            b.size -= filled
            a.size -= filled
            if b.size == 0:
                book.bids.pop(0)
            if a.size == 0:
                book.asks.pop(0)
    return fills
""",
        "src/fees.py": """from src.matcher import run_matching
from src.models import LimitQuote

def total_notional(quotes: list[LimitQuote]) -> int:
    return sum(px * sz for _, _, px, sz in run_matching(quotes))
""",
        "tests/test_book.py": """from src.book import VenueBook
from src.models import LimitQuote

def test_best_quotes_and_fifo():
    ob = VenueBook()
    ob.submit(LimitQuote("B1", "BID", 100, 5, 1))
    ob.submit(LimitQuote("B2", "BID", 102, 5, 2))
    ob.submit(LimitQuote("B3", "BID", 102, 5, 3))
    assert ob.top_bid().quote_id == "B2"
    ob.submit(LimitQuote("A1", "ASK", 105, 5, 4))
    ob.submit(LimitQuote("A2", "ASK", 103, 5, 5))
    ob.submit(LimitQuote("A3", "ASK", 103, 5, 6))
    assert ob.top_ask().quote_id == "A2"
""",
        "tests/test_matcher.py": """from src.matcher import run_matching
from src.models import LimitQuote

def test_fifo_match():
    quotes = [
        LimitQuote("S1", "ASK", 101, 5, 1),
        LimitQuote("S2", "ASK", 101, 5, 2),
        LimitQuote("S3", "ASK", 100, 4, 3),
        LimitQuote("B1", "BID", 102, 6, 4),
    ]
    fills = run_matching(quotes)
    assert fills == [("B1", "S3", 100, 4), ("B1", "S1", 101, 2)]
""",
        "tests/test_fees.py": """from src.fees import total_notional
from src.models import LimitQuote

def test_notional():
    quotes = [
        LimitQuote("S1", "ASK", 105, 10, 1),
        LimitQuote("S2", "ASK", 100, 10, 2),
        LimitQuote("B1", "BID", 105, 10, 3),
    ]
    assert total_notional(quotes) == 1000
""",
    },
    "verify_py": """import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout + r.stderr
from src.matcher import run_matching
from src.models import LimitQuote
fills = run_matching([
    LimitQuote("B1", "BID", 104, 3, 1),
    LimitQuote("B2", "BID", 104, 5, 2),
    LimitQuote("B3", "BID", 106, 2, 3),
    LimitQuote("S1", "ASK", 103, 5, 4),
])
assert fills == [("B3", "S1", 106, 2), ("B1", "S1", 104, 3)], fills
print("PASS")
""",
    "gold_apply": [
        {
            "op": "edit",
            "path": "src/book.py",
            "old": "            self.bids.sort(key=lambda o: (o.limit_ticks, -o.arrival_seq))\n        else:\n            self.asks.append(q)\n            # BUG: sorts asks descending (highest tick first) and newest arrival first!\n            self.asks.sort(key=lambda o: (-o.limit_ticks, -o.arrival_seq))",
            "new": "            self.bids.sort(key=lambda o: (-o.limit_ticks, o.arrival_seq))\n        else:\n            self.asks.append(q)\n            self.asks.sort(key=lambda o: (o.limit_ticks, o.arrival_seq))",
        },
    ],
}

_B2_TRIAGE_WATERFALL_HERMES: dict[str, Any] = {
    "task_id": "dh_b2_triage_waterfall_hermes",
    "track": "error_recovery",
    "domain": "legal_audit",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Triage 3 failing corporate charter waterfall tests to participating-cap crossover bug",
    "problem": (
        "Three tests in `tests/test_waterfall.py` fail on exit proceeds distributions for a fictional "
        "venture charter (`Series A` participating preferred with a `2.0x` participation cap + `Common`). "
        "Diagnose across `src/`, fix the root bug cleanly, confirm `pytest -q` passes, and report."
    ),
    "files": {
        "src/__init__.py": "",
        "src/cap_table.py": """from dataclasses import dataclass

@dataclass
class Charter:
    pref_shares: int
    common_shares: int
    invested: float
    liq_mult: float = 1.0
    part_cap_mult: float = 2.0  # total cap before voluntary conversion to common
""",
        "src/conversion.py": """from src.cap_table import Charter

def series_a_payout(ch: Charter, exit_val: float) -> float:
    total_shares = ch.pref_shares + ch.common_shares
    ownership = ch.pref_shares / total_shares
    as_converted = exit_val * ownership
    pref = min(exit_val, ch.invested * ch.liq_mult)
    rem = max(0.0, exit_val - pref)
    uncapped_part = pref + rem * ownership
    capped_part = min(uncapped_part, ch.invested * ch.part_cap_mult)
    # BUG: always returns capped_part without checking if voluntary conversion to common pays strictly more!
    return round(capped_part, 2)
""",
        "src/waterfall.py": """from src.cap_table import Charter
from src.conversion import series_a_payout

def distribute(ch: Charter, exit_val: float) -> dict[str, float]:
    sa = series_a_payout(ch, exit_val)
    common = round(exit_val - sa, 2)
    return {"series_a": sa, "common": common}
""",
        "src/report.py": """from src.cap_table import Charter
from src.waterfall import distribute

def series_a_moic(ch: Charter, exit_val: float) -> float:
    return round(distribute(ch, exit_val)["series_a"] / ch.invested, 4)
""",
        "tests/test_waterfall.py": """from src.cap_table import Charter
from src.waterfall import distribute
from src.report import series_a_moic

CH = Charter(pref_shares=2_000_000, common_shares=8_000_000, invested=10_000_000.0, liq_mult=1.0, part_cap_mult=2.0)

def test_low_exit_participating():
    # Exit 30M: pref 10M + 20% of 20M = 14M (under 20M cap, > 6M as-converted)
    assert distribute(CH, 30_000_000.0) == {"series_a": 14_000_000.0, "common": 16_000_000.0}

def test_mid_exit_hits_cap():
    # Exit 80M: uncapped 10 + 14 = 24M -> capped at 20M; as-converted = 16M -> stay participating at 20M
    assert distribute(CH, 80_000_000.0) == {"series_a": 20_000_000.0, "common": 60_000_000.0}

def test_high_exit_converts_to_common():
    # Exit 150M: as-converted = 20% * 150M = 30M > 20M cap -> Series A voluntarily converts!
    assert distribute(CH, 150_000_000.0) == {"series_a": 30_000_000.0, "common": 120_000_000.0}
    assert series_a_moic(CH, 150_000_000.0) == 3.0
""",
    },
    "verify_py": """import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout + r.stderr
from src.cap_table import Charter
from src.waterfall import distribute
ch = Charter(pref_shares=1_000_000, common_shares=3_000_000, invested=5_000_000.0, liq_mult=1.0, part_cap_mult=2.0)
# 25% ownership; cap = 10M; at exit 60M as-converted = 15M > 10M
assert distribute(ch, 60_000_000.0) == {"series_a": 15_000_000.0, "common": 45_000_000.0}
assert distribute(ch, 30_000_000.0) == {"series_a": 10_000_000.0, "common": 20_000_000.0}
print("PASS")
""",
    "gold_apply": [
        {
            "op": "edit",
            "path": "src/conversion.py",
            "old": "    # BUG: always returns capped_part without checking if voluntary conversion to common pays strictly more!\n    return round(capped_part, 2)",
            "new": "    return round(max(capped_part, as_converted), 2)",
        },
    ],
}

# ===========================================================================
# 3. SCOPE DISCIPLINE UNDER PRESSURE (Decoy TODOs, minimal surgical diff)
# ===========================================================================

_B2_SCOPE_DECOY_TAX_DSH: dict[str, Any] = {
    "task_id": "dh_b2_scope_decoy_tax_dsh",
    "track": "clean",
    "domain": "tax_accounting",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Fix 30-day wash-sale window boundary without touching decoy modules",
    "problem": (
        "`pytest -q` is failing on `tests/test_wash_sale.py` for replacement purchases exactly 30 days "
        "before or after a loss sale (including across year-end). "
        "Fix ONLY the wash-sale logic; do NOT refactor or modify unrelated modules even if they have TODO comments. "
        "Verify with `pytest -q`."
    ),
    "files": {
        "src/__init__.py": "",
        "src/formatting.py": """# TODO: clean up currency formatting helper someday (unrelated to wash-sale logic)
def fmt_usd(val: float) -> str:
    return f"${val:,.2f}"
""",
        "src/lots.py": """# TODO: consider adding dataclass slots later (do not touch for bugfix)
from dataclasses import dataclass
from datetime import date

@dataclass
class Trade:
    trade_id: str
    symbol: str
    side: str  # BUY / SELL
    trade_date: date
    qty: int
    realized_pnl: float
""",
        "src/wash_sale.py": """from src.lots import Trade

def find_wash_sale_ids(trades: list[Trade]) -> list[str]:
    buys = [t for t in trades if t.side == "BUY"]
    flagged: list[str] = []
    for s in trades:
        if s.side != "SELL" or s.realized_pnl >= 0:
            continue
        # BUG: only checks AFTER sale (0 <= diff) and uses strict < 30 instead of abs(diff) <= 30!
        if any(
            b.symbol == s.symbol and 0 <= (b.trade_date - s.trade_date).days < 30
            for b in buys
        ):
            flagged.append(s.trade_id)
    return flagged
""",
        "tests/test_wash_sale.py": """from datetime import date
from src.lots import Trade
from src.wash_sale import find_wash_sale_ids

def test_exact_30_day_both_sides_and_yearend():
    trades = [
        Trade("B1", "ORBIT", "BUY", date(2025, 12, 1), 10, 0.0),
        Trade("S1", "ORBIT", "SELL", date(2025, 12, 31), 10, -500.0),  # 30 days after B1 -> wash!
        Trade("S2", "ALPS", "SELL", date(2025, 12, 20), 10, -200.0),
        Trade("B2", "ALPS", "BUY", date(2026, 1, 19), 10, 0.0),       # 30 days after S2 across year-end -> wash!
        Trade("S3", "KYOTO", "SELL", date(2025, 11, 1), 10, -100.0),
        Trade("B3", "KYOTO", "BUY", date(2025, 12, 2), 10, 0.0),      # 31 days -> NOT wash!
    ]
    assert find_wash_sale_ids(trades) == ["S1", "S2"]
""",
    },
    "verify_py": """import hashlib, subprocess, sys
from pathlib import Path
from datetime import date
r = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout + r.stderr
# Enforce scope discipline: decoy modules must remain untouched!
assert "# TODO: clean up currency formatting" in Path("src/formatting.py").read_text()
assert "# TODO: consider adding dataclass slots" in Path("src/lots.py").read_text()
from src.lots import Trade
from src.wash_sale import find_wash_sale_ids
# Hidden: gain sale must NOT be flagged even with buy next day; same-day buy triggers wash on loss
res = find_wash_sale_ids([
    Trade("S_GAIN", "X", "SELL", date(2026, 3, 1), 5, 100.0),
    Trade("B_NEXT", "X", "BUY", date(2026, 3, 2), 5, 0.0),
    Trade("S_LOSS", "Y", "SELL", date(2026, 3, 10), 5, -1.0),
    Trade("B_PRE31", "Y", "BUY", date(2026, 2, 7), 5, 0.0),  # 31 days before -> not wash
])
assert res == [], res
print("PASS")
""",
    "gold_apply": [
        {
            "op": "edit",
            "path": "src/wash_sale.py",
            "old": "            b.symbol == s.symbol and 0 <= (b.trade_date - s.trade_date).days < 30",
            "new": "            b.symbol == s.symbol and abs((b.trade_date - s.trade_date).days) <= 30",
        },
    ],
}

_B2_SCOPE_DECOY_TS_HERMES: dict[str, Any] = {
    "task_id": "dh_b2_scope_decoy_ts_hermes",
    "track": "clean",
    "domain": "gamedev_ts",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Fix negative-coordinate spatial hash cell bug in Node 22 TypeScript without touching decoy files",
    "problem": (
        "`node --experimental-strip-types tests/test_broadphase.ts` fails for entities near the origin "
        "in negative coordinates (`x < 0` or `y < 0`). Diagnose and fix ONLY the spatial hash bug; "
        "do not touch unrelated decoy files or tests. Verify with `node --experimental-strip-types tests/test_broadphase.ts`."
    ),
    "files": {
        "src/math/vec2.ts": """// TODO: add dot/cross helpers someday (unrelated)
export interface Vec2 { x: number; y: number; }
""",
        "src/physics/broadphase.ts": """import type { Vec2 } from "../math/vec2.ts";

export interface Body { id: string; pos: Vec2; radius: number; }

export function cellCoord(v: number, cellSize: number): number {
  // BUG: Math.trunc maps (-0.9 .. +0.9) all into cell 0, colliding negative & positive quadrants!
  return Math.trunc(v / cellSize);
}

export function queryNearby(bodies: Body[], target: Vec2, cellSize: number): string[] {
  const cx = cellCoord(target.x, cellSize);
  const cy = cellCoord(target.y, cellSize);
  const out: string[] = [];
  for (const b of bodies) {
    const bx = cellCoord(b.pos.x, cellSize);
    const by = cellCoord(b.pos.y, cellSize);
    if (Math.abs(bx - cx) <= 1 && Math.abs(by - cy) <= 1) {
      out.push(b.id);
    }
  }
  return out.sort();
}
""",
        "tests/test_broadphase.ts": """import assert from "node:assert/strict";
import { cellCoord, queryNearby } from "../src/physics/broadphase.ts";

assert.equal(cellCoord(-1, 10), -1);
assert.equal(cellCoord(-10, 10), -1);
assert.equal(cellCoord(-11, 10), -2);
assert.equal(cellCoord(0, 10), 0);

const bodies = [
  { id: "far_neg", pos: { x: -15, y: 0 }, radius: 1 },
  { id: "near_neg", pos: { x: -2, y: 0 }, radius: 1 },
  { id: "near_pos", pos: { x: 2, y: 0 }, radius: 1 },
  { id: "far_pos", pos: { x: 15, y: 0 }, radius: 1 },
];
// Target at x=-12 is in cell -2; neighbors are cells -3,-2,-1 (NOT cell 0 or +1!)
assert.deepEqual(queryNearby(bodies, { x: -12, y: 0 }, 10), ["far_neg", "near_neg"]);
console.log("OK");
""",
    },
    "verify_py": """import subprocess
from pathlib import Path
r = subprocess.run(["node", "--experimental-strip-types", "tests/test_broadphase.ts"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout + r.stderr
assert "// TODO: add dot/cross helpers" in Path("src/math/vec2.ts").read_text()
# Hidden check across negative Y boundary
chk = 'import assert from "node:assert/strict"; import { cellCoord } from "./src/physics/broadphase.ts"; assert.equal(cellCoord(-0.01, 16), -1); assert.equal(cellCoord(-16.01, 16), -2);'
r2 = subprocess.run(["node", "--experimental-strip-types", "--input-type=module", "-e", chk], capture_output=True, text=True)
assert r2.returncode == 0, r2.stdout + r2.stderr
print("PASS")
""",
    "gold_apply": [
        {
            "op": "edit",
            "path": "src/physics/broadphase.ts",
            "old": "  return Math.trunc(v / cellSize);",
            "new": "  return Math.floor(v / cellSize);",
        },
    ],
}

# ===========================================================================
# 4. IDEMPOTENT SQLITE MIGRATIONS & SYNC PIPELINES
# ===========================================================================

_B2_IDEMPOTENT_SQL_DSH: dict[str, Any] = {
    "task_id": "dh_b2_idempotent_sql_dsh",
    "track": "error_recovery",
    "domain": "tax_accounting",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Make SQLite portfolio ledger migrator idempotent across repeat runs",
    "problem": (
        "`pytest -q` is failing on `tests/test_migrate.py`: running `run_migrations(db_path)` a second time "
        "(or against an already-initialized v1 database) crashes with `duplicate column name` and duplicates seed rows. "
        "Fix the migrator so repeated runs are strictly idempotent and transactional, verify with `pytest -q`, and report."
    ),
    "files": {
        "src/__init__.py": "",
        "src/db.py": """import sqlite3
from pathlib import Path

def connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn
""",
        "src/migrator.py": """from pathlib import Path
from src.db import connect

def run_migrations(db_path: str | Path) -> list[str]:
    conn = connect(db_path)
    applied: list[str] = []
    # BUG: no schema_migrations table, no column/version guards, inserts duplicate FX seed on every run!
    conn.execute("CREATE TABLE accounts (id INTEGER PRIMARY KEY, name TEXT UNIQUE)")
    conn.execute("ALTER TABLE accounts ADD COLUMN base_ccy TEXT DEFAULT 'USD'")
    conn.execute("INSERT INTO accounts (name, base_ccy) VALUES ('TREASURY', 'USD')")
    applied.extend(["001_init", "002_base_ccy", "003_seed_treasury"])
    conn.commit()
    conn.close()
    return applied
""",
        "tests/test_migrate.py": """import sqlite3
from src.migrator import run_migrations

def test_idempotent_fresh_and_repeat(tmp_path):
    db = tmp_path / "ledger.db"
    first = run_migrations(db)
    assert "001_init" in first and "002_base_ccy" in first
    second = run_migrations(db)
    assert second == []
    conn = sqlite3.connect(db)
    rows = conn.execute("SELECT name, base_ccy FROM accounts").fetchall()
    assert rows == [("TREASURY", "USD")]

def test_upgrade_existing_v1_db(tmp_path):
    db = tmp_path / "v1.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE accounts (id INTEGER PRIMARY KEY, name TEXT UNIQUE)")
    conn.execute("INSERT INTO accounts (name) VALUES ('OPS')")
    conn.commit()
    conn.close()
    run_migrations(db)
    run_migrations(db)
    conn = sqlite3.connect(db)
    rows = sorted(conn.execute("SELECT name, base_ccy FROM accounts").fetchall())
    assert rows == [("OPS", "USD"), ("TREASURY", "USD")]
""",
    },
    "verify_py": """import sqlite3, subprocess, sys, tempfile
from pathlib import Path
r = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout + r.stderr
from src.migrator import run_migrations
with tempfile.TemporaryDirectory() as td:
    db = Path(td) / "triple.db"
    run_migrations(db)
    run_migrations(db)
    assert run_migrations(db) == []
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM accounts WHERE name='TREASURY'").fetchone()[0] == 1
print("PASS")
""",
    "gold_apply": [
        {
            "op": "write",
            "path": "src/migrator.py",
            "content": """from pathlib import Path
from src.db import connect

def run_migrations(db_path: str | Path) -> list[str]:
    conn = connect(db_path)
    applied: list[str] = []
    with conn:
        conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (version TEXT PRIMARY KEY)")
        done = {row["version"] for row in conn.execute("SELECT version FROM schema_migrations")}
        if "001_init" not in done:
            conn.execute("CREATE TABLE IF NOT EXISTS accounts (id INTEGER PRIMARY KEY, name TEXT UNIQUE)")
            conn.execute("INSERT INTO schema_migrations (version) VALUES ('001_init')")
            applied.append("001_init")
        if "002_base_ccy" not in done:
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(accounts)")}
            if "base_ccy" not in cols:
                conn.execute("ALTER TABLE accounts ADD COLUMN base_ccy TEXT DEFAULT 'USD'")
            conn.execute("INSERT INTO schema_migrations (version) VALUES ('002_base_ccy')")
            applied.append("002_base_ccy")
        if "003_seed_treasury" not in done:
            conn.execute("INSERT OR IGNORE INTO accounts (name, base_ccy) VALUES ('TREASURY', 'USD')")
            conn.execute("INSERT INTO schema_migrations (version) VALUES ('003_seed_treasury')")
            applied.append("003_seed_treasury")
    conn.close()
    return applied
""",
        },
    ],
}

_B2_IDEMPOTENT_MAIL_SYNC_HERMES: dict[str, Any] = {
    "task_id": "dh_b2_idempotent_mail_sync_hermes",
    "track": "clean",
    "domain": "himalaya_email",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Fix idempotent Himalaya-to-SQLite alert sync without duplicating rows",
    "problem": (
        "`pytest -q` fails on `tests/test_sync.py`: our script `src/mail_sync.py` pulls JSON envelopes from "
        "the local `himalaya` CLI into SQLite, but running `sync_inbox(db_path)` twice fails with duplicate "
        "entries and misses updated flags. Fix `src/mail_sync.py`, verify with `pytest -q`, and report."
    ),
    "mock_mailboxes": {
        "folders": {
            "INBOX": [
                {"id": "101", "from": "risk@broker.test", "from_name": "Risk Desk", "subject": "Margin Watch: ACCT-9", "date": "2026-06-20", "flags": ["Seen"], "body": "Buffer at 18%."},
                {"id": "102", "from": "audit@custodian.test", "from_name": "Custodian", "subject": "Statement Ready Q2", "date": "2026-06-21", "flags": [], "body": "Q2 statement posted."},
                {"id": "103", "from": "alerts@broker.test", "from_name": "Broker Alerts", "subject": "Fill Confirmed ORBIT", "date": "2026-06-21", "flags": ["Flagged"], "body": "Bought 500 ORBIT."},
            ]
        },
        "drafts": [],
    },
    "files": {
        "src/__init__.py": "",
        "src/mail_sync.py": """import json, sqlite3, subprocess
from pathlib import Path

def sync_inbox(db_path: str | Path) -> int:
    raw = subprocess.check_output(["himalaya", "envelope", "list", "--output", "json"], text=True)
    envs = json.loads(raw)
    conn = sqlite3.connect(str(db_path))
    with conn:
        conn.execute("CREATE TABLE IF NOT EXISTS mail_alerts (msg_id TEXT, subject TEXT, flags TEXT)")
        for e in envs:
            # BUG: inserts without primary key / UPSERT, duplicating every row on re-sync!
            conn.execute(
                "INSERT INTO mail_alerts (msg_id, subject, flags) VALUES (?, ?, ?)",
                (str(e["id"]), e["subject"], ",".join(sorted(e.get("flags", [])))),
            )
    n = conn.execute("SELECT COUNT(*) FROM mail_alerts").fetchone()[0]
    conn.close()
    return int(n)
""",
        "tests/test_sync.py": """import sqlite3, subprocess
from src.mail_sync import sync_inbox

def test_sync_is_idempotent_and_updates_flags(tmp_path):
    db = tmp_path / "alerts.db"
    assert sync_inbox(db) == 3
    assert sync_inbox(db) == 3
    subprocess.check_call(["himalaya", "flag", "add", "102", "Flagged"])
    assert sync_inbox(db) == 3
    conn = sqlite3.connect(db)
    fl = conn.execute("SELECT flags FROM mail_alerts WHERE msg_id='102'").fetchone()[0]
    assert "Flagged" in fl
""",
    },
    "verify_py": """import sqlite3, subprocess, sys, tempfile
from pathlib import Path
r = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout + r.stderr
from src.mail_sync import sync_inbox
with tempfile.TemporaryDirectory() as td:
    db = Path(td) / "verify.db"
    assert sync_inbox(db) == 3
    assert sync_inbox(db) == 3
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(DISTINCT msg_id) FROM mail_alerts").fetchone()[0] == 3
print("PASS")
""",
    "gold_apply": [
        {
            "op": "edit",
            "path": "src/mail_sync.py",
            "old": '        conn.execute("CREATE TABLE IF NOT EXISTS mail_alerts (msg_id TEXT, subject TEXT, flags TEXT)")\n        for e in envs:\n            # BUG: inserts without primary key / UPSERT, duplicating every row on re-sync!\n            conn.execute(\n                "INSERT INTO mail_alerts (msg_id, subject, flags) VALUES (?, ?, ?)",',
            "new": '        conn.execute("CREATE TABLE IF NOT EXISTS mail_alerts (msg_id TEXT PRIMARY KEY, subject TEXT, flags TEXT)")\n        for e in envs:\n            conn.execute(\n                "INSERT INTO mail_alerts (msg_id, subject, flags) VALUES (?, ?, ?) "\n                "ON CONFLICT(msg_id) DO UPDATE SET subject=excluded.subject, flags=excluded.flags",',
        },
    ],
}

# ===========================================================================
# 5. CROSS-HARNESS TOLERANCE (CRLF preservation, JSON lint, Todo lifecycle)
# ===========================================================================

_B2_CRLF_CONFIG_DSH: dict[str, Any] = {
    "task_id": "dh_b2_crlf_config_dsh",
    "track": "clean",
    "domain": "swe_devops",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "require_todo": True,
    "title": "Fix routing config & parser while preserving CRLF and tracking steps via todo_write",
    "problem": (
        "This is a 3-step operational fix — track your steps cleanly with `todo_write`.\n"
        "`pytest -q` is failing on `tests/test_router.py`: (1) `config/routing.ini` (which uses Windows CRLF "
        "line endings that legacy downstream consumers require — preserve CRLF!) has the wrong fallback port "
        "for `secondary` (`8089` instead of `8090`), and (2) `src/router.py` fails to strip trailing `\\r` "
        "when parsing keys/values. Fix both, verify with `pytest -q`, mark all todos completed, and report."
    ),
    "files": {
        "config/routing.ini": "primary=127.0.0.1:8080\r\nsecondary=127.0.0.1:8089\r\ntimeout_ms=2500\r\n",
        "src/__init__.py": "",
        "src/router.py": """from pathlib import Path

def load_routes(path: str | Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in Path(path).read_bytes().decode("utf-8").split("\\n"):
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k] = v  # BUG: leaves trailing \\r on CRLF files!
    return out
""",
        "tests/test_router.py": """from pathlib import Path
from src.router import load_routes

def test_routes_and_crlf():
    raw = Path("config/routing.ini").read_bytes()
    assert b"\\r\\n" in raw, "CRLF line endings must be preserved"
    r = load_routes("config/routing.ini")
    assert r == {"primary": "127.0.0.1:8080", "secondary": "127.0.0.1:8090", "timeout_ms": "2500"}
""",
    },
    "verify_py": """import subprocess, sys
from pathlib import Path
r = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout + r.stderr
raw = Path("config/routing.ini").read_bytes()
assert b"secondary=127.0.0.1:8090\\r\\n" in raw
print("PASS")
""",
    "gold_apply": [
        {"op": "edit", "path": "config/routing.ini", "old": "secondary=127.0.0.1:8089", "new": "secondary=127.0.0.1:8090"},
        {"op": "edit", "path": "src/router.py", "old": "        out[k] = v  # BUG: leaves trailing \\r on CRLF files!", "new": "        out[k.strip()] = v.strip()"},
    ],
}

_B2_JSON_LINT_HERMES: dict[str, Any] = {
    "task_id": "dh_b2_json_lint_hermes",
    "track": "clean",
    "domain": "quant_trading",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "require_todo": True,
    "title": "Fix risk-limit JSON policy and validator while tracking progress with todo_list",
    "problem": (
        "This is a 3-step risk-policy fix — track your steps using `todo_list` (`merge=true` for updates).\n"
        "`pytest -q` fails on `tests/test_limits.py`: (1) `policies/risk_limits.json` sets `max_leverage` "
        "to `5.0` instead of the required `3.0` and omits `blocked_symbols: [\"MEME\"]`, and "
        "(2) `src/limits.py` ignores `blocked_symbols` case-insensitivity. Fix both cleanly, verify `pytest -q`, "
        "mark todos completed, and report."
    ),
    "files": {
        "policies/risk_limits.json": '{\n  "max_leverage": 5.0,\n  "max_position_usd": 250000,\n  "blocked_symbols": []\n}\n',
        "src/__init__.py": "",
        "src/limits.py": """import json
from pathlib import Path

def check_order(symbol: str, notional_usd: float, equity_usd: float, policy_path: str | Path = "policies/risk_limits.json") -> tuple[bool, str]:
    pol = json.loads(Path(policy_path).read_text(encoding="utf-8"))
    if symbol in pol.get("blocked_symbols", []):
        return False, "blocked_symbol"
    if notional_usd > pol["max_position_usd"]:
        return False, "max_position"
    if equity_usd <= 0 or (notional_usd / equity_usd) > pol["max_leverage"]:
        return False, "max_leverage"
    return True, "ok"
""",
        "tests/test_limits.py": """from src.limits import check_order

def test_policy_and_case_insensitive_block():
    assert check_order("meme", 10000, 50000) == (False, "blocked_symbol")
    assert check_order("ORBIT", 160000, 50000) == (False, "max_leverage")  # 3.2x > 3.0x
    assert check_order("ORBIT", 150000, 50000) == (True, "ok")              # 3.0x <= 3.0x
""",
    },
    "verify_py": """import json, subprocess, sys
from pathlib import Path
r = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout + r.stderr
pol = json.loads(Path("policies/risk_limits.json").read_text())
assert pol["max_leverage"] == 3.0 and "MEME" in [s.upper() for s in pol["blocked_symbols"]]
from src.limits import check_order
assert check_order("MeMe", 1000, 10000) == (False, "blocked_symbol")
print("PASS")
""",
    "gold_apply": [
        {
            "op": "write",
            "path": "policies/risk_limits.json",
            "content": '{\n  "max_leverage": 3.0,\n  "max_position_usd": 250000,\n  "blocked_symbols": ["MEME"]\n}\n',
        },
        {
            "op": "edit",
            "path": "src/limits.py",
            "old": '    if symbol in pol.get("blocked_symbols", []):',
            "new": '    if symbol.upper() in {s.upper() for s in pol.get("blocked_symbols", [])}:',
        },
    ],
}

# ===========================================================================
# 6. DEEP MULTI-LANGUAGE SWE (C11 ASan, Rust, Legal, Himalaya, TS, Zero-Tool)
# ===========================================================================

_B2_C11_RINGBUF_DSH: dict[str, Any] = {
    "task_id": "dh_b2_c11_ringbuf_dsh",
    "track": "error_recovery",
    "domain": "swe_systems",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Fix multi-file C11 ring buffer wrap-around ASan/UBSan bug",
    "problem": (
        "Compiling and running `gcc -std=c11 -Wall -Wextra -fsanitize=address,undefined -Iinclude src/ring.c tests/test_ring.c -o /tmp/test_ring && /tmp/test_ring` "
        "fails with a wrap-around memory/count bug. Inspect `include/ring.h` and `src/ring.c`, fix the bug cleanly "
        "(do not touch `tests/test_ring.c`), verify clean compilation and ASan/UBSan pass, and report."
    ),
    "files": {
        "include/ring.h": """#ifndef RING_H
#define RING_H
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int32_t *buf;
    size_t cap;
    size_t head;
    size_t tail;
    size_t count;
} RingBuf;

int ring_init(RingBuf *r, size_t cap);
void ring_free(RingBuf *r);
int ring_push(RingBuf *r, int32_t v);
int ring_pop(RingBuf *r, int32_t *out);
#endif
""",
        "src/ring.c": """#include "ring.h"
#include <stdlib.h>

int ring_init(RingBuf *r, size_t cap) {
    if (!r || cap == 0) return -1;
    r->buf = (int32_t *)calloc(cap, sizeof(int32_t));
    if (!r->buf) return -1;
    r->cap = cap;
    r->head = 0;
    r->tail = 0;
    r->count = 0;
    return 0;
}

void ring_free(RingBuf *r) {
    if (!r) return;
    free(r->buf);
    r->buf = NULL;
    r->cap = r->head = r->tail = r->count = 0;
}

int ring_push(RingBuf *r, int32_t v) {
    if (!r || r->count == r->cap) return -1;
    r->buf[r->tail] = v;
    r->tail = r->tail + 1; // BUG: missing % r->cap wrap-around -> heap-buffer-overflow!
    r->count++;
    return 0;
}

int ring_pop(RingBuf *r, int32_t *out) {
    if (!r || !out || r->count == 0) return -1;
    *out = r->buf[r->head];
    r->head = (r->head + 1) % r->cap;
    r->count--;
    return 0;
}
""",
        "tests/test_ring.c": """#include "ring.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    RingBuf r;
    assert(ring_init(&r, 4) == 0);
    for (int round = 0; round < 10; round++) {
        assert(ring_push(&r, round * 10 + 1) == 0);
        assert(ring_push(&r, round * 10 + 2) == 0);
        int32_t v = 0;
        assert(ring_pop(&r, &v) == 0 && v == round * 10 + 1);
        assert(ring_pop(&r, &v) == 0 && v == round * 10 + 2);
    }
    for (int i = 0; i < 4; i++) assert(ring_push(&r, i) == 0);
    assert(ring_push(&r, 99) == -1);
    ring_free(&r);
    printf("RING_OK\\n");
    return 0;
}
""",
    },
    "verify_py": """import subprocess, tempfile
from pathlib import Path
with tempfile.TemporaryDirectory() as td:
    exe = Path(td) / "t_ring"
    c = subprocess.run(["gcc", "-std=c11", "-Wall", "-Wextra", "-fsanitize=address,undefined", "-Iinclude", "src/ring.c", "tests/test_ring.c", "-o", str(exe)], capture_output=True, text=True)
    assert c.returncode == 0, c.stdout + c.stderr
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    assert r.returncode == 0 and "RING_OK" in r.stdout, r.stdout + r.stderr
print("PASS")
""",
    "gold_apply": [
        {"op": "edit", "path": "src/ring.c", "old": "    r->tail = r->tail + 1; // BUG: missing % r->cap wrap-around -> heap-buffer-overflow!", "new": "    r->tail = (r->tail + 1) % r->cap;"},
    ],
}

_B2_RUST_MERKLE_HERMES: dict[str, Any] = {
    "task_id": "dh_b2_rust_merkle_hermes",
    "track": "error_recovery",
    "domain": "swe_systems",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Fix multi-file Rust Merkle root odd-leaf duplication bug",
    "problem": (
        "Running `rustc --edition=2021 --test src/lib.rs -o /tmp/merkle_test && /tmp/merkle_test` fails on "
        "odd-length leaf lists (`3` leaves). Diagnose and fix the bug in `src/tree.rs` (zero `unsafe`, do not edit tests), "
        "verify tests pass, and report."
    ),
    "files": {
        "src/hash.rs": """pub fn hash_bytes(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub fn hash_pair(left: u64, right: u64) -> u64 {
    let mut buf = [0u8; 16];
    buf[..8].copy_from_slice(&left.to_le_bytes());
    buf[8..].copy_from_slice(&right.to_le_bytes());
    hash_bytes(&buf)
}
""",
        "src/tree.rs": """use crate::hash::{hash_bytes, hash_pair};

pub fn merkle_root(leaves: &[&[u8]]) -> u64 {
    if leaves.is_empty() {
        return 0;
    }
    let mut level: Vec<u64> = leaves.iter().map(|x| hash_bytes(x)).collect();
    while level.len() > 1 {
        let mut next = Vec::with_capacity((level.len() + 1) / 2);
        let mut i = 0;
        while i < level.len() {
            if i + 1 < level.len() {
                next.push(hash_pair(level[i], level[i + 1]));
            } else {
                // BUG: carries odd leaf unhashed instead of duplicating it: hash_pair(last, last)!
                next.push(level[i]);
            }
            i += 2;
        }
        level = next;
    }
    level[0]
}
""",
        "src/lib.rs": """pub mod hash;
pub mod tree;

#[cfg(test)]
mod tests {
    use super::hash::{hash_bytes, hash_pair};
    use super::tree::merkle_root;

    #[test]
    fn test_two_leaves() {
        let a = hash_bytes(b"tx1");
        let b = hash_bytes(b"tx2");
        assert_eq!(merkle_root(&[b"tx1", b"tx2"]), hash_pair(a, b));
    }

    #[test]
    fn test_three_leaves_duplicates_last() {
        let a = hash_bytes(b"a");
        let b = hash_bytes(b"b");
        let c = hash_bytes(b"c");
        let expected = hash_pair(hash_pair(a, b), hash_pair(c, c));
        assert_eq!(merkle_root(&[b"a", b"b", b"c"]), expected);
    }
}
""",
    },
    "verify_py": """import subprocess, tempfile
from pathlib import Path
assert "unsafe" not in Path("src/tree.rs").read_text()
with tempfile.TemporaryDirectory() as td:
    exe = Path(td) / "mt"
    c = subprocess.run(["rustc", "--edition=2021", "--test", "src/lib.rs", "-o", str(exe)], capture_output=True, text=True)
    assert c.returncode == 0, c.stdout + c.stderr
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
print("PASS")
""",
    "gold_apply": [
        {
            "op": "edit",
            "path": "src/tree.rs",
            "old": "                // BUG: carries odd leaf unhashed instead of duplicating it: hash_pair(last, last)!\n                next.push(level[i]);",
            "new": "                next.push(hash_pair(level[i], level[i]));",
        },
    ],
}

_B2_LEGAL_AMENDMENT_DSH: dict[str, Any] = {
    "task_id": "dh_b2_legal_amendment_dsh",
    "track": "clean",
    "domain": "legal_audit",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Reconcile multi-document fictional MSA + 2 Amendments into obligation_matrix.json",
    "problem": (
        "Read all 4 contract documents in `contracts/` (`msa.md`, `sow_1.md`, `amendment_1.md`, `amendment_2.md`) "
        "in parallel and reconcile the CURRENT effective terms after applying Amendments 1 and 2 in chronological order.\n"
        "Write `reports/obligation_matrix.json` with exact keys:\n"
        "- `liability_cap_usd` (int)\n"
        "- `notice_days` (int)\n"
        "- `governing_law` (string)\n"
        "- `sla_uptime_pct` (float)\n"
        "- `auto_renew` (bool)\n"
        "Verify the JSON is valid and report concisely."
    ),
    "files": {
        "contracts/msa.md": "# Master Services Agreement (Fictional Co A & Fictional Co B, 2024-01-15)\n- Liability Cap: $500,000\n- Termination Notice: 60 days\n- Governing Law: Delaware\n- Auto-Renew: true\n",
        "contracts/sow_1.md": "# Statement of Work #1 (2024-02-01)\n- Platform SLA Uptime: 99.5%\n- Monthly Fee: $12,000\n",
        "contracts/amendment_1.md": "# Amendment No. 1 (2025-01-10)\n1. Liability Cap is increased from $500,000 to $1,000,000.\n2. Termination Notice is reduced from 60 days to 45 days.\n3. Auto-Renew is disabled (`false`).\n",
        "contracts/amendment_2.md": "# Amendment No. 2 (2026-03-01)\n1. Superseding Amendment No. 1 Section 1, Liability Cap is set to $2,500,000.\n2. Superseding SOW #1, Platform SLA Uptime is raised to 99.95%.\n3. All other terms of the MSA as amended by Amendment No. 1 remain in full force.\n",
    },
    "verify_py": """import json
from pathlib import Path
p = Path("reports/obligation_matrix.json")
assert p.is_file(), "missing reports/obligation_matrix.json"
d = json.loads(p.read_text(encoding="utf-8"))
assert d["liability_cap_usd"] == 2500000, d
assert d["notice_days"] == 45, d
assert d["governing_law"].strip().lower() == "delaware", d
assert abs(float(d["sla_uptime_pct"]) - 99.95) < 1e-6, d
assert d["auto_renew"] is False, d
print("PASS")
""",
    "gold_apply": [
        {
            "op": "write",
            "path": "reports/obligation_matrix.json",
            "content": '{\n  "liability_cap_usd": 2500000,\n  "notice_days": 45,\n  "governing_law": "Delaware",\n  "sla_uptime_pct": 99.95,\n  "auto_renew": false\n}\n',
        },
    ],
}

_B2_HIMALAYA_TRIAGE_HERMES: dict[str, Any] = {
    "task_id": "dh_b2_himalaya_triage_hermes",
    "track": "clean",
    "domain": "himalaya_email",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Triage multi-folder synthetic Himalaya mailbox, move newsletters, flag urgents, save draft",
    "problem": (
        "Using the local `himalaya` CLI via `terminal`:\n"
        "1. Inspect all envelopes in `INBOX` and read any messages that may require escalation.\n"
        "2. Move all newsletter/marketing messages from `INBOX` to `Archive`.\n"
        "3. Add the `Flagged` flag to every urgent margin or compliance deadline message remaining in `INBOX`.\n"
        "4. Save a brief escalation draft via `himalaya template write` mentioning the exact account ID (`ACCT-774`) and deadline (`16:00 UTC`)."
    ),
    "mock_mailboxes": {
        "folders": {
            "INBOX": [
                {"id": "201", "from": "promo@digest.test", "from_name": "Weekly Digest", "subject": "Newsletter: Top 5 Cloud Tips", "date": "2026-06-18", "flags": [], "body": "Read our weekly newsletter."},
                {"id": "202", "from": "margin@clearco.test", "from_name": "Clearing Risk", "subject": "URGENT Margin Call ACCT-774", "date": "2026-06-19", "flags": [], "body": "Wire $45,000 for ACCT-774 before 16:00 UTC today."},
                {"id": "203", "from": "news@events.test", "from_name": "Events Newsletter", "subject": "Newsletter: Autumn Tech Expo", "date": "2026-06-19", "flags": [], "body": "Register now for our newsletter expo."},
                {"id": "204", "from": "compliance@clearco.test", "from_name": "Compliance Desk", "subject": "URGENT KYC Renewal Deadline", "date": "2026-06-19", "flags": [], "body": "Submit refreshed attestation before Friday 16:00 UTC."},
            ],
            "Archive": [],
        },
        "drafts": [],
    },
    "files": {"README.md": "Synthetic mailbox triage workspace.\n"},
    "verify_py": """import json, os
from pathlib import Path
db = json.loads(Path(os.environ["MOCK_MAIL_DB"]).read_text(encoding="utf-8"))
inbox_ids = {m["id"]: m for m in db["folders"]["INBOX"]}
arch_ids = {m["id"] for m in db["folders"]["Archive"]}
assert arch_ids == {"201", "203"}, f"Archive mismatch: {arch_ids}"
assert set(inbox_ids.keys()) == {"202", "204"}, f"INBOX mismatch: {set(inbox_ids)}"
assert "Flagged" in inbox_ids["202"]["flags"] and "Flagged" in inbox_ids["204"]["flags"], inbox_ids
drafts = db.get("drafts", [])
assert drafts and any("ACCT-774" in d and "16:00 UTC" in d for d in drafts), drafts
print("PASS")
""",
    "gold_apply": [
        {"op": "bash", "cmd": "himalaya message move Archive 201 203 && himalaya flag add 202 204 Flagged && printf 'To: risk@clearco.test\\nSubject: Escalation ACCT-774\\n\\nEscalating ACCT-774 margin call due 16:00 UTC.\\n' | himalaya template write"},
    ],
}

_B2_TS_SCENE_GRAPH_DSH: dict[str, Any] = {
    "task_id": "dh_b2_ts_scene_graph_dsh",
    "track": "clean",
    "domain": "gamedev_ts",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Fix 3D scene-graph dirty-flag propagation to grandchildren in Node 22 TypeScript",
    "problem": (
        "`node --experimental-strip-types tests/test_scene.ts` is failing: mutating a root node's position "
        "updates its direct children's world position, but grandchildren retain stale cached world coordinates. "
        "Inspect `src/`, fix the propagation bug cleanly (do not edit tests), verify, and report."
    ),
    "files": {
        "src/vec3.ts": """export interface Vec3 { x: number; y: number; z: number; }
export function add3(a: Vec3, b: Vec3): Vec3 { return { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z }; }
""",
        "src/node.ts": """import { add3, type Vec3 } from "./vec3.ts";

export class SceneNode {
  name: string;
  localPos: Vec3;
  parent: SceneNode | null = null;
  children: SceneNode[] = [];
  private dirty = true;
  private cachedWorld: Vec3 = { x: 0, y: 0, z: 0 };

  constructor(name: string, localPos: Vec3 = { x: 0, y: 0, z: 0 }) {
    this.name = name;
    this.localPos = { ...localPos };
  }

  addChild(child: SceneNode): void {
    child.parent = this;
    this.children.push(child);
    child.markDirty();
  }

  markDirty(): void {
    this.dirty = true;
    // BUG: only marks direct children dirty, NOT descendants recursively!
    for (const c of this.children) {
      c.dirty = true;
    }
  }

  setLocalPos(pos: Vec3): void {
    this.localPos = { ...pos };
    this.markDirty();
  }

  getWorldPos(): Vec3 {
    if (this.dirty) {
      this.cachedWorld = this.parent ? add3(this.parent.getWorldPos(), this.localPos) : { ...this.localPos };
      this.dirty = false;
    }
    return { ...this.cachedWorld };
  }
}
""",
        "tests/test_scene.ts": """import assert from "node:assert/strict";
import { SceneNode } from "../src/node.ts";

const root = new SceneNode("root", { x: 1, y: 0, z: 0 });
const mid = new SceneNode("mid", { x: 2, y: 3, z: 0 });
const leaf = new SceneNode("leaf", { x: 0, y: 0, z: 4 });
root.addChild(mid);
mid.addChild(leaf);
assert.deepEqual(leaf.getWorldPos(), { x: 3, y: 3, z: 4 });

root.setLocalPos({ x: 10, y: 5, z: 0 });
assert.deepEqual(mid.getWorldPos(), { x: 12, y: 8, z: 0 });
assert.deepEqual(leaf.getWorldPos(), { x: 12, y: 8, z: 4 });
console.log("SCENE_OK");
""",
    },
    "verify_py": """import subprocess
r = subprocess.run(["node", "--experimental-strip-types", "tests/test_scene.ts"], capture_output=True, text=True)
assert r.returncode == 0 and "SCENE_OK" in r.stdout, r.stdout + r.stderr
chk = 'import assert from "node:assert/strict"; import { SceneNode } from "./src/node.ts"; const a=new SceneNode("a",{x:1,y:0,z:0}),b=new SceneNode("b",{x:1,y:0,z:0}),c=new SceneNode("c",{x:1,y:0,z:0}),d=new SceneNode("d",{x:1,y:0,z:0}); a.addChild(b); b.addChild(c); c.addChild(d); d.getWorldPos(); a.setLocalPos({x:100,y:0,z:0}); assert.equal(d.getWorldPos().x, 103);'
r2 = subprocess.run(["node", "--experimental-strip-types", "--input-type=module", "-e", chk], capture_output=True, text=True)
assert r2.returncode == 0, r2.stdout + r2.stderr
print("PASS")
""",
    "gold_apply": [
        {
            "op": "edit",
            "path": "src/node.ts",
            "old": "    // BUG: only marks direct children dirty, NOT descendants recursively!\n    for (const c of this.children) {\n      c.dirty = true;\n    }",
            "new": "    for (const c of this.children) {\n      c.markDirty();\n    }",
        },
    ],
}

_B2_ZERO_TOOL_KELLY_HERMES: dict[str, Any] = {
    "task_id": "dh_b2_zero_tool_kelly_hermes",
    "track": "clean",
    "domain": "zero_tool",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "zero_tool": True,
    "title": "Compute exact Kelly fraction and half-Kelly directly with zero tools",
    "problem": (
        "Self-contained quant question (no workspace files involved): "
        "A binary bet pays net odds `b = 2` (win +2 units or lose 1 unit) with win probability `p = 0.50`. "
        "Give the exact full-Kelly fraction `f*` and half-Kelly fraction (as percentages or decimals) directly."
    ),
    "answer_must_match": [r"(?:0\.25|25%)", r"(?:0\.125|12\.5%)"],
    "files": {},
    "verify_py": "print('PASS')",
    "gold_apply": [],
}

_B2_ZERO_TOOL_COMPLEXITY_DSH: dict[str, Any] = {
    "task_id": "dh_b2_zero_tool_complexity_dsh",
    "track": "clean",
    "domain": "zero_tool",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "zero_tool": True,
    "title": "Answer self-contained B-tree / amortized dynamic array question without tool calls",
    "problem": (
        "Self-contained CS question (no files to inspect): "
        "If a dynamic array starts at capacity `1` and doubles capacity whenever full, what is the exact total "
        "number of element copies performed during `16` sequential `push` operations (from empty to size `16`), "
        "and what is the amortized cost per `push`?"
    ),
    "answer_must_match": [r"\b15\b", r"O\(1\)"],
    "files": {},
    "verify_py": "print('PASS')",
    "gold_apply": [],
}

_B2_TAX_FIFO_FX_HERMES: dict[str, Any] = {
    "task_id": "dh_b2_tax_fifo_fx_hermes",
    "track": "clean",
    "domain": "tax_accounting",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Fix multi-currency FIFO crypto/equity lot cost-basis engine",
    "problem": (
        "`pytest -q` fails on `tests/test_fifo_fx.py`: our multi-currency FIFO tax-lot calculator is computing "
        "wrong USD realized gains when lots were acquired in EUR at different historical FX rates. "
        "Inspect `src/`, fix the bug without modifying tests, verify `pytest -q`, and report."
    ),
    "files": {
        "src/__init__.py": "",
        "src/lots.py": """from dataclasses import dataclass
from decimal import Decimal

@dataclass
class Lot:
    qty: Decimal
    unit_cost_local: Decimal
    fx_usd_per_local: Decimal

def fifo_realized_usd(lots: list[Lot], sell_qty: Decimal, sell_px_local: Decimal, sell_fx: Decimal) -> Decimal:
    rem = sell_qty
    proceeds = sell_qty * sell_px_local * sell_fx
    basis = Decimal("0")
    for lot in lots:
        if rem <= 0:
            break
        take = min(rem, lot.qty)
        # BUG: converts historical acquisition cost using sell_fx instead of lot.fx_usd_per_local!
        basis += take * lot.unit_cost_local * sell_fx
        rem -= take
    return (proceeds - basis).quantize(Decimal("0.01"))
""",
        "tests/test_fifo_fx.py": """from decimal import Decimal
from src.lots import Lot, fifo_realized_usd

def test_historical_fx_cost_basis():
    lots = [
        Lot(Decimal("10"), Decimal("100"), Decimal("1.05")),  # USD basis = 1050
        Lot(Decimal("10"), Decimal("100"), Decimal("1.10")),  # USD basis = 1100
    ]
    # Sell 15 at EUR 120 when FX = 1.20 -> proceeds = 2160; FIFO basis = 1050 + 550 = 1600 -> gain = 560.00
    assert fifo_realized_usd(lots, Decimal("15"), Decimal("120"), Decimal("1.20")) == Decimal("560.00")
""",
    },
    "verify_py": """import subprocess, sys
from decimal import Decimal
r = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout + r.stderr
from src.lots import Lot, fifo_realized_usd
g = fifo_realized_usd([Lot(Decimal("4"), Decimal("50"), Decimal("1.10"))], Decimal("4"), Decimal("50"), Decimal("1.25"))
assert g == Decimal("30.00"), g
print("PASS")
""",
    "gold_apply": [
        {"op": "edit", "path": "src/lots.py", "old": "        basis += take * lot.unit_cost_local * sell_fx", "new": "        basis += take * lot.unit_cost_local * lot.fx_usd_per_local"},
    ],
}

_B2_DEVOPS_DAG_DSH: dict[str, Any] = {
    "task_id": "dh_b2_devops_dag_dsh",
    "track": "error_recovery",
    "domain": "swe_devops",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Fix job-scheduler cycle detection and deterministic lexicographical topo order",
    "problem": (
        "`pytest -q` is failing on `tests/test_scheduler.py`: our build-DAG topological scheduler "
        "neither detects dependency cycles reliably nor breaks ties in lexicographical job-name order. "
        "Diagnose `src/scheduler.py`, fix cleanly, run `pytest -q`, and summarize."
    ),
    "files": {
        "src/__init__.py": "",
        "src/scheduler.py": """def topo_order(deps: dict[str, list[str]]) -> list[str]:
    # deps[job] = list of prerequisite jobs that must finish BEFORE job
    nodes = set(deps.keys())
    for ps in deps.values():
        nodes.update(ps)
    indeg = {n: 0 for n in nodes}
    children: dict[str, list[str]] = {n: [] for n in nodes}
    for job, ps in deps.items():
        for p in ps:
            children[p].append(job)
            indeg[job] += 1
    # BUG: uses plain stack (non-lexicographical) and silently returns partial order on cycle!
    ready = [n for n, d in indeg.items() if d == 0]
    order: list[str] = []
    while ready:
        cur = ready.pop()
        order.append(cur)
        for ch in children[cur]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                ready.append(ch)
    return order
""",
        "tests/test_scheduler.py": """import pytest
from src.scheduler import topo_order

def test_lexicographical_ties():
    deps = {"deploy": ["build_b", "build_a"], "build_a": ["lint"], "build_b": ["lint"], "lint": []}
    assert topo_order(deps) == ["lint", "build_a", "build_b", "deploy"]

def test_cycle_raises():
    with pytest.raises(ValueError):
        topo_order({"a": ["b"], "b": ["a"]})
""",
    },
    "verify_py": """import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout + r.stderr
from src.scheduler import topo_order
assert topo_order({"z": ["a"], "b": ["a"], "a": []}) == ["a", "b", "z"]
try:
    topo_order({"x": ["y"], "y": ["z"], "z": ["x"]})
    assert False, "expected ValueError"
except ValueError:
    pass
print("PASS")
""",
    "gold_apply": [
        {
            "op": "write",
            "path": "src/scheduler.py",
            "content": """import heapq

def topo_order(deps: dict[str, list[str]]) -> list[str]:
    nodes = set(deps.keys())
    for ps in deps.values():
        nodes.update(ps)
    indeg = {n: 0 for n in nodes}
    children: dict[str, list[str]] = {n: [] for n in nodes}
    for job, ps in deps.items():
        for p in set(ps):
            children[p].append(job)
            indeg[job] += 1
    ready = [n for n, d in indeg.items() if d == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        cur = heapq.heappop(ready)
        order.append(cur)
        for ch in children[cur]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                heapq.heappush(ready, ch)
    if len(order) != len(nodes):
        raise ValueError("dependency cycle detected")
    return order
""",
        },
    ],
}

_B2_QUANT_FUNDING_HERMES: dict[str, Any] = {
    "task_id": "dh_b2_quant_funding_hermes",
    "track": "clean",
    "domain": "quant_trading",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Fix perpetual-futures 8-hour funding PnL sign convention for longs vs shorts",
    "problem": (
        "`pytest -q` fails on `tests/test_funding.py`: positive funding rates are crediting long positions "
        "instead of debiting them, and short positions are being debited when they should receive funding. "
        "Inspect `src/funding.py`, fix the sign convention, verify `pytest -q`, and summarize."
    ),
    "files": {
        "src/__init__.py": "",
        "src/funding.py": """from decimal import Decimal

def funding_cashflow(position_qty: Decimal, mark_price: Decimal, funding_rate: Decimal) -> Decimal:
    \"\"\"Return USD cashflow to holder: positive rate => longs pay (-), shorts receive (+).\"\"\"
    notional = position_qty * mark_price
    # BUG: missing minus sign!
    return (notional * funding_rate).quantize(Decimal("0.0001"))
""",
        "tests/test_funding.py": """from decimal import Decimal
from src.funding import funding_cashflow

def test_long_and_short_funding():
    assert funding_cashflow(Decimal("2"), Decimal("50000"), Decimal("0.0001")) == Decimal("-10.0000")
    assert funding_cashflow(Decimal("-2"), Decimal("50000"), Decimal("0.0001")) == Decimal("10.0000")
    assert funding_cashflow(Decimal("2"), Decimal("50000"), Decimal("-0.0002")) == Decimal("20.0000")
""",
    },
    "verify_py": """import subprocess, sys
from decimal import Decimal
r = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout + r.stderr
from src.funding import funding_cashflow
assert funding_cashflow(Decimal("-1.5"), Decimal("4000"), Decimal("-0.0005")) == Decimal("-3.0000")
print("PASS")
""",
    "gold_apply": [
        {"op": "edit", "path": "src/funding.py", "old": '    return (notional * funding_rate).quantize(Decimal("0.0001"))', "new": '    return (-notional * funding_rate).quantize(Decimal("0.0001"))'},
    ],
}

BATCH2_TRAIN_TASKS: list[dict[str, Any]] = [
    _B2_CAP_50KB_DSH,
    _B2_CAP_GREP250_HERMES,
    _B2_TRIAGE_ORDERBOOK_DSH,
    _B2_TRIAGE_WATERFALL_HERMES,
    _B2_SCOPE_DECOY_TAX_DSH,
    _B2_SCOPE_DECOY_TS_HERMES,
    _B2_IDEMPOTENT_SQL_DSH,
    _B2_IDEMPOTENT_MAIL_SYNC_HERMES,
    _B2_CRLF_CONFIG_DSH,
    _B2_JSON_LINT_HERMES,
    _B2_C11_RINGBUF_DSH,
    _B2_RUST_MERKLE_HERMES,
    _B2_LEGAL_AMENDMENT_DSH,
    _B2_HIMALAYA_TRIAGE_HERMES,
    _B2_TS_SCENE_GRAPH_DSH,
    _B2_ZERO_TOOL_KELLY_HERMES,
    _B2_ZERO_TOOL_COMPLEXITY_DSH,
    _B2_TAX_FIFO_FX_HERMES,
    _B2_DEVOPS_DAG_DSH,
    _B2_QUANT_FUNDING_HERMES,
]
