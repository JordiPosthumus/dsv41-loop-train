#!/usr/bin/env python3
"""Clean-Room MIT DSH + Hermes Agent Tasks — Part 1: Quant/Trading, Tax-Lot, Legal Audit, Mock Himalaya CLI.

100% synthetic MIT fixtures & fictional companies/portfolios/inboxes (ZERO private data).
Includes:
  - TRAIN_TASKS_PART1 (16 tasks: 5 Quant, 5 Tax-Lot, 3 Legal, 3 Himalaya)
  - EVAL_TASKS_PART1  (4 strictly disjoint held-out benchmark tasks: 1 per domain)

Every task ships with:
  - `task_id`, `domain`, `harness` ("dsh" or "hermes", balanced 50/50), `split` ("train" or "eval")
  - `title`, `problem`, `files` (workspace dict), optional `mock_mailboxes` (for `himalaya` shim)
  - `verify_py` (deterministic hidden verification script executed inside `td` returning exit 0 on pass)
  - `gold_apply` (list of edits/writes/commands proving 100% solvability in `--self-test`)
"""
from __future__ import annotations

from typing import Any

# ===========================================================================
# 1. QUANT / TRADING (Synthetic IBKR Flex-XML & Kraken L2/Funding/Analytics)
# ===========================================================================

_QUANT_IBKR_FLEX: dict[str, Any] = {
    "task_id": "dh_quant_ibkr_flex_vwap",
    "track": "error_recovery",
    "domain": "quant_trading",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Fix IBKR-style Flex XML partial-fill VWAP and FX conversion",
    "problem": (
        "Our multi-file trade analytics package parses synthetic IBKR-style Flex XML fills (`data/flex_fills.xml`) "
        "and computes per-order USD VWAP and net PnL. `pytest -q` is failing.\n"
        "Inspect the codebase, diagnose and fix the bugs across `src/parser.py`, `src/fx.py`, and `src/metrics.py`, "
        "verify with `pytest -q`, and report what you fixed."
    ),
    "files": {
        "data/flex_fills.xml": """<FlexQueryResponse>
  <Trades>
    <Trade orderID="ORD-100" tradeID="T1" symbol="ORBIT" currency="USD" buySell="BUY" quantity="40" tradePrice="100.00" ibCommission="-1.20" />
    <Trade orderID="ORD-100" tradeID="T2" symbol="ORBIT" currency="USD" buySell="BUY" quantity="60" tradePrice="102.50" ibCommission="-1.80" />
    <Trade orderID="ORD-200" tradeID="T3" symbol="ALPS" currency="EUR" buySell="BUY" quantity="50" tradePrice="80.00" ibCommission="-2.00" />
    <Trade orderID="ORD-300" tradeID="T4" symbol="KYOTO" currency="JPY" buySell="SELL" quantity="-200" tradePrice="1500.00" ibCommission="-300.00" />
  </Trades>
</FlexQueryResponse>
""",
        "src/__init__.py": "",
        "src/fx.py": """from decimal import Decimal

# Rates quoted as USD per 1 unit of foreign currency (e.g., 1 EUR = 1.10 USD, 1 JPY = 0.0065 USD)
USD_PER_UNIT = {
    "USD": Decimal("1.0"),
    "EUR": Decimal("1.10"),
    "GBP": Decimal("1.28"),
    "JPY": Decimal("0.0065"),
}


def to_usd(amount: Decimal, currency: str) -> Decimal:
    rate = USD_PER_UNIT[currency]
    return (amount / rate).quantize(Decimal("0.0001"))
""",
        "src/parser.py": """from dataclasses import dataclass
from decimal import Decimal
import xml.etree.ElementTree as ET


@dataclass
class Fill:
    order_id: str
    trade_id: str
    symbol: str
    currency: str
    side: str
    quantity: Decimal
    price: Decimal
    commission: Decimal


def parse_flex_xml(xml_text: str) -> list[Fill]:
    root = ET.fromstring(xml_text)
    out: list[Fill] = []
    for elem in root.findall(".//Trade"):
        out.append(
            Fill(
                order_id=elem.attrib["tradeID"],
                trade_id=elem.attrib["tradeID"],
                symbol=elem.attrib["symbol"],
                currency=elem.attrib["currency"],
                side=elem.attrib["buySell"],
                quantity=Decimal(elem.attrib["quantity"]),
                price=Decimal(elem.attrib["tradePrice"]),
                commission=Decimal(elem.attrib["ibCommission"]),
            )
        )
    return out
""",
        "src/metrics.py": """from collections import defaultdict
from decimal import Decimal
from src.fx import to_usd
from src.parser import Fill


def summarize_orders_usd(fills: list[Fill]) -> dict[str, dict[str, Decimal]]:
    groups: dict[str, list[Fill]] = defaultdict(list)
    for f in fills:
        groups[f.order_id].append(f)

    summary: dict[str, dict[str, Decimal]] = {}
    for oid, grp in groups.items():
        total_abs_qty = sum((abs(f.quantity) for f in grp), Decimal("0"))
        gross_usd = sum((abs(f.quantity) * to_usd(f.price, f.currency) for f in grp), Decimal("0"))
        fee_usd = sum((to_usd(f.commission, f.currency) for f in grp), Decimal("0"))
        vwap_usd = (gross_usd / total_abs_qty).quantize(Decimal("0.0001"))
        summary[oid] = {
            "symbol": grp[0].symbol,
            "qty": total_abs_qty,
            "vwap_usd": vwap_usd,
            "gross_usd": gross_usd.quantize(Decimal("0.0001")),
            "fee_usd": fee_usd.quantize(Decimal("0.0001")),
        }
    return summary
""",
        "tests/test_flex.py": """from decimal import Decimal
from pathlib import Path
from src.parser import parse_flex_xml
from src.metrics import summarize_orders_usd


def test_flex_orders_grouped_and_converted():
    xml_text = Path("data/flex_fills.xml").read_text(encoding="utf-8")
    fills = parse_flex_xml(xml_text)
    s = summarize_orders_usd(fills)
    assert set(s.keys()) == {"ORD-100", "ORD-200", "ORD-300"}
    assert s["ORD-100"]["qty"] == Decimal("100")
    assert s["ORD-100"]["vwap_usd"] == Decimal("101.5000")
    assert s["ORD-100"]["fee_usd"] == Decimal("3.0000")
    assert s["ORD-200"]["vwap_usd"] == Decimal("88.0000")
    assert s["ORD-200"]["fee_usd"] == Decimal("2.2000")
""",
    },
    "verify_py": """import subprocess, sys
from decimal import Decimal
from pathlib import Path
from src.parser import parse_flex_xml
from src.metrics import summarize_orders_usd

rc = subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False).returncode
assert rc == 0, "public pytest failed"
fills = parse_flex_xml(Path("data/flex_fills.xml").read_text(encoding="utf-8"))
s = summarize_orders_usd(fills)
assert s["ORD-300"]["qty"] == Decimal("200")
assert s["ORD-300"]["vwap_usd"] == Decimal("9.7500")
assert s["ORD-300"]["gross_usd"] == Decimal("1950.0000")
assert s["ORD-300"]["fee_usd"] == Decimal("1.9500")
# Also check positive rebate commission sign handling (rebate = negative fee cost)
rebate_xml = '''<FlexQueryResponse><Trades>
  <Trade orderID="ORD-R" tradeID="TR1" symbol="ORBIT" currency="GBP" buySell="BUY" quantity="10" tradePrice="50.00" ibCommission="0.50" />
</Trades></FlexQueryResponse>'''
sr = summarize_orders_usd(parse_flex_xml(rebate_xml))
assert sr["ORD-R"]["vwap_usd"] == Decimal("64.0000")
assert sr["ORD-R"]["fee_usd"] == Decimal("-0.6400")
""",
    "gold_apply": [
        {"op": "edit", "path": "src/fx.py", "old": "    return (amount / rate).quantize(Decimal(\"0.0001\"))", "new": "    return (amount * rate).quantize(Decimal(\"0.0001\"))"},
        {"op": "edit", "path": "src/parser.py", "old": "                order_id=elem.attrib[\"tradeID\"],", "new": "                order_id=elem.attrib[\"orderID\"],"},
        {"op": "edit", "path": "src/metrics.py", "old": "        fee_usd = sum((to_usd(f.commission, f.currency) for f in grp), Decimal(\"0\"))", "new": "        fee_usd = sum((to_usd(-f.commission, f.currency) for f in grp), Decimal(\"0\"))"},
    ],
}

_QUANT_KRAKEN_OB: dict[str, Any] = {
    "task_id": "dh_quant_kraken_orderbook",
    "track": "error_recovery",
    "domain": "quant_trading",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Fix Kraken-style L2 orderbook matching, slippage, and fee tier boundary",
    "problem": (
        "Our Kraken-style L2 orderbook execution simulator (`src/orderbook.py`, `src/fees.py`, `src/sim.py`) has "
        "failing tests under `pytest -q`. Fix the orderbook side sorting, post-only crossing guard, and 30-day "
        "volume fee-tier boundary so all tests pass."
    ),
    "files": {
        "src/__init__.py": "",
        "src/fees.py": """from decimal import Decimal

# (min_30d_volume_usd, maker_bps, taker_bps)
TIERS = [
    (Decimal("0"), Decimal("25"), Decimal("40")),
    (Decimal("50000"), Decimal("20"), Decimal("35")),
    (Decimal("100000"), Decimal("14"), Decimal("24")),
    (Decimal("500000"), Decimal("10"), Decimal("20")),
]


def fee_bps(volume_30d_usd: Decimal, is_maker: bool) -> Decimal:
    maker_bps, taker_bps = TIERS[0][1], TIERS[0][2]
    for threshold, m, t in TIERS:
        if volume_30d_usd > threshold:
            maker_bps, taker_bps = m, t
    return maker_bps if is_maker else taker_bps
""",
        "src/orderbook.py": """from decimal import Decimal


class L2Book:
    def __init__(self, bids: list[tuple[str, str]], asks: list[tuple[str, str]]):
        self.bids = sorted([(Decimal(p), Decimal(q)) for p, q in bids], key=lambda x: x[0])
        self.asks = sorted([(Decimal(p), Decimal(q)) for p, q in asks], key=lambda x: x[0], reverse=True)

    @property
    def best_bid(self) -> Decimal:
        return self.bids[0][0]

    @property
    def best_ask(self) -> Decimal:
        return self.asks[0][0]

    def sweep(self, side: str, qty: Decimal) -> tuple[Decimal, Decimal]:
        levels = self.asks if side == "buy" else self.bids
        rem = qty
        cost = Decimal("0")
        filled = Decimal("0")
        for px, sz in levels:
            if rem <= 0:
                break
            take = min(rem, sz)
            cost += take * px
            filled += take
            rem -= take
        if filled == 0:
            raise ValueError("empty book")
        return filled, cost / filled
""",
        "src/sim.py": """from decimal import Decimal
from src.fees import fee_bps
from src.orderbook import L2Book


def simulate_order(
    book: L2Book,
    side: str,
    qty: Decimal,
    volume_30d_usd: Decimal,
    limit_price: Decimal | None = None,
    post_only: bool = False,
) -> dict:
    if post_only:
        if limit_price is None:
            raise ValueError("post_only requires limit_price")
        if side == "buy" and limit_price > book.best_ask:
            return {"status": "rejected", "reason": "post_only_cross"}
        if side == "sell" and limit_price < book.best_bid:
            return {"status": "rejected", "reason": "post_only_cross"}
        bps = fee_bps(volume_30d_usd, is_maker=True)
        return {"status": "resting", "price": limit_price, "fee_bps": bps}

    filled, avg_px = book.sweep(side, qty)
    ref_px = book.best_ask if side == "buy" else book.best_bid
    slip_bps = ((avg_px - ref_px) / ref_px * Decimal("10000")) if side == "buy" else ((ref_px - avg_px) / ref_px * Decimal("10000"))
    bps = fee_bps(volume_30d_usd, is_maker=False)
    fee_usd = (filled * avg_px * bps / Decimal("10000")).quantize(Decimal("0.0001"))
    return {
        "status": "filled",
        "filled": filled,
        "avg_price": avg_px.quantize(Decimal("0.01")),
        "slippage_bps": slip_bps.quantize(Decimal("0.01")),
        "fee_bps": bps,
        "fee_usd": fee_usd,
    }
""",
        "tests/test_sim.py": """from decimal import Decimal
from src.orderbook import L2Book
from src.sim import simulate_order


def make_book():
    return L2Book(
        bids=[("99.50", "5"), ("100.00", "3"), ("99.00", "10")],
        asks=[("101.00", "4"), ("100.50", "2"), ("102.00", "10")],
    )


def test_market_buy_sweeps_lowest_asks():
    b = make_book()
    assert b.best_bid == Decimal("100.00")
    assert b.best_ask == Decimal("100.50")
    r = simulate_order(b, "buy", Decimal("4"), Decimal("100000"))
    assert r["avg_price"] == Decimal("100.75")
    assert r["fee_bps"] == Decimal("24")


def test_post_only_rejects_touching_best_opposite():
    b = make_book()
    r = simulate_order(b, "buy", Decimal("1"), Decimal("50000"), limit_price=Decimal("100.50"), post_only=True)
    assert r["status"] == "rejected"
""",
    },
    "verify_py": """import subprocess, sys
from decimal import Decimal
from src.orderbook import L2Book
from src.sim import simulate_order

assert subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False).returncode == 0
b = L2Book(
    bids=[("99.50", "5"), ("100.00", "3"), ("99.00", "10")],
    asks=[("101.00", "4"), ("100.50", "2"), ("102.00", "10")],
)
rs = simulate_order(b, "sell", Decimal("5"), Decimal("500000"))
assert rs["avg_price"] == Decimal("99.80")
assert rs["fee_bps"] == Decimal("20")
assert rs["slippage_bps"] == Decimal("20.00")
rp = simulate_order(b, "sell", Decimal("1"), Decimal("50000"), limit_price=Decimal("100.00"), post_only=True)
assert rp["status"] == "rejected"
rp2 = simulate_order(b, "sell", Decimal("1"), Decimal("50000"), limit_price=Decimal("100.25"), post_only=True)
assert rp2["status"] == "resting" and rp2["fee_bps"] == Decimal("20")
""",
    "gold_apply": [
        {"op": "edit", "path": "src/fees.py", "old": "        if volume_30d_usd > threshold:", "new": "        if volume_30d_usd >= threshold:"},
        {"op": "edit", "path": "src/orderbook.py", "old": "        self.bids = sorted([(Decimal(p), Decimal(q)) for p, q in bids], key=lambda x: x[0])\n        self.asks = sorted([(Decimal(p), Decimal(q)) for p, q in asks], key=lambda x: x[0], reverse=True)", "new": "        self.bids = sorted([(Decimal(p), Decimal(q)) for p, q in bids], key=lambda x: x[0], reverse=True)\n        self.asks = sorted([(Decimal(p), Decimal(q)) for p, q in asks], key=lambda x: x[0])"},
        {"op": "edit", "path": "src/sim.py", "old": "        if side == \"buy\" and limit_price > book.best_ask:\n            return {\"status\": \"rejected\", \"reason\": \"post_only_cross\"}\n        if side == \"sell\" and limit_price < book.best_bid:", "new": "        if side == \"buy\" and limit_price >= book.best_ask:\n            return {\"status\": \"rejected\", \"reason\": \"post_only_cross\"}\n        if side == \"sell\" and limit_price <= book.best_bid:"},
    ],
}

_QUANT_SHARPE_DRAWDOWN: dict[str, Any] = {
    "task_id": "dh_quant_sharpe_sortino_dd",
    "domain": "quant_trading",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Fix Sortino downside deviation and max drawdown duration in portfolio stats",
    "problem": (
        "Run `pytest -q` to see the failures in `analytics/stats.py` and `analytics/drawdown.py`. "
        "Fix Sortino downside deviation (must use full-sample N in the denominator, not only negative-return count) "
        "and max-drawdown peak/trough index tracking, then re-verify."
    ),
    "files": {
        "analytics/__init__.py": "",
        "analytics/stats.py": """import math


def annualized_sortino(daily_returns: list[float], target: float = 0.0, periods: int = 252) -> float:
    if not daily_returns:
        return 0.0
    excess = [r - target for r in daily_returns]
    mean_excess = sum(excess) / len(excess)
    downside = [min(0.0, e) ** 2 for e in excess if e < 0.0]
    if not downside:
        return float("inf") if mean_excess > 0 else 0.0
    dd = math.sqrt(sum(downside) / len(downside))
    return (mean_excess / dd) * math.sqrt(periods)
""",
        "analytics/drawdown.py": """def max_drawdown(equity_curve: list[float]) -> dict:
    if not equity_curve:
        return {"max_dd": 0.0, "peak_idx": 0, "trough_idx": 0}
    peak = equity_curve[0]
    peak_idx = 0
    best_dd = 0.0
    best_peak_idx = 0
    best_trough_idx = 0
    for i, val in enumerate(equity_curve):
        if val > peak:
            peak = val
            peak_idx = i
        dd = (peak - val) / peak if peak > 0 else 0.0
        if dd > best_dd:
            best_dd = dd
            best_trough_idx = i
    return {"max_dd": round(best_dd, 6), "peak_idx": best_peak_idx, "trough_idx": best_trough_idx}
""",
        "tests/test_analytics.py": """import math
from analytics.stats import annualized_sortino
from analytics.drawdown import max_drawdown


def test_sortino_full_n_denominator():
    rets = [0.02, 0.01, -0.01, 0.02]
    # mean=0.01, downside_sq_sum=0.0001, full-N dd=sqrt(0.0001/4)=0.005 -> ratio=2 * sqrt(252)
    expected = 2.0 * math.sqrt(252)
    assert math.isclose(annualized_sortino(rets), expected, rel_tol=1e-6)


def test_max_drawdown_tracks_true_peak_idx():
    curve = [100.0, 120.0, 110.0, 150.0, 105.0, 140.0]
    res = max_drawdown(curve)
    assert res["max_dd"] == 0.3
    assert res["peak_idx"] == 3
    assert res["trough_idx"] == 4
""",
    },
    "verify_py": """import math, subprocess, sys
from analytics.stats import annualized_sortino
from analytics.drawdown import max_drawdown

assert subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False).returncode == 0
r = annualized_sortino([0.01, 0.01, 0.01, -0.03], target=0.0, periods=1)
assert math.isclose(r, 0.0, abs_tol=1e-9)
r2 = annualized_sortino([0.03, 0.01, 0.01, -0.01], target=0.01, periods=1)
# excess = [0.02, 0, 0, -0.02], mean=0 -> 0
assert math.isclose(r2, 0.0, abs_tol=1e-9)
d = max_drawdown([50.0, 80.0, 80.0, 60.0])
assert d["max_dd"] == 0.25 and d["peak_idx"] in (1, 2) and d["trough_idx"] == 3
""",
    "gold_apply": [
        {"op": "edit", "path": "analytics/stats.py", "old": "    dd = math.sqrt(sum(downside) / len(downside))", "new": "    dd = math.sqrt(sum(downside) / len(daily_returns))"},
        {"op": "edit", "path": "analytics/drawdown.py", "old": "        if dd > best_dd:\n            best_dd = dd\n            best_trough_idx = i", "new": "        if dd > best_dd:\n            best_dd = dd\n            best_peak_idx = peak_idx\n            best_trough_idx = i"},
    ],
}

_QUANT_PERP_FUNDING: dict[str, Any] = {
    "task_id": "dh_quant_perp_funding_pnl",
    "domain": "quant_trading",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Fix perpetual futures funding sign and maintenance margin ratio",
    "problem": (
        "Tests in `tests/test_perp.py` are failing for our synthetic perpetual futures engine (`perp/funding.py`, "
        "`perp/account.py`). Positive funding rate means longs pay shorts; negative means shorts pay longs. "
        "Fix both funding settlement and account equity/margin calculation and verify with `pytest -q`."
    ),
    "files": {
        "perp/__init__.py": "",
        "perp/funding.py": """from decimal import Decimal


def funding_cashflow(position_qty: Decimal, mark_price: Decimal, funding_rate: Decimal) -> Decimal:
    # position_qty > 0 is long, < 0 is short.
    # Positive funding_rate: longs pay (-), shorts receive (+).
    notional = position_qty * mark_price
    return (notional * funding_rate).quantize(Decimal("0.0001"))
""",
        "perp/account.py": """from decimal import Decimal
from perp.funding import funding_cashflow


class PerpAccount:
    def __init__(self, collateral: Decimal, maint_margin_rate: Decimal = Decimal("0.05")):
        self.collateral = collateral
        self.maint_margin_rate = maint_margin_rate
        self.qty = Decimal("0")
        self.entry_price = Decimal("0")
        self.realized_funding = Decimal("0")

    def open_position(self, qty: Decimal, price: Decimal) -> None:
        self.qty = qty
        self.entry_price = price

    def apply_funding(self, mark_price: Decimal, rate: Decimal) -> Decimal:
        cf = funding_cashflow(self.qty, mark_price, rate)
        self.realized_funding += cf
        self.collateral += cf
        return cf

    def unrealized_pnl(self, mark_price: Decimal) -> Decimal:
        return ((mark_price - self.entry_price) * self.qty).quantize(Decimal("0.0001"))

    def equity(self, mark_price: Decimal) -> Decimal:
        return (self.collateral + self.unrealized_pnl(mark_price)).quantize(Decimal("0.0001"))

    def is_liquidatable(self, mark_price: Decimal) -> bool:
        notional = self.qty * mark_price
        maint_req = notional * self.maint_margin_rate
        return self.equity(mark_price) < maint_req
""",
        "tests/test_perp.py": """from decimal import Decimal
from perp.account import PerpAccount


def test_long_pays_positive_funding():
    acc = PerpAccount(Decimal("1000"))
    acc.open_position(Decimal("2"), Decimal("5000"))
    cf = acc.apply_funding(Decimal("5000"), Decimal("0.0005"))
    assert cf == Decimal("-5.0000")
    assert acc.collateral == Decimal("995.0000")


def test_short_liquidation_uses_abs_notional():
    acc = PerpAccount(Decimal("1000"), maint_margin_rate=Decimal("0.05"))
    acc.open_position(Decimal("-2"), Decimal("5000"))
    # Price jumps to 5300: uPnL = -600, equity = 400, notional = 10600, maint = 530 -> liquidatable!
    assert acc.is_liquidatable(Decimal("5300")) is True
""",
    },
    "verify_py": """import subprocess, sys
from decimal import Decimal
from perp.account import PerpAccount

assert subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False).returncode == 0
acc = PerpAccount(Decimal("1000"), maint_margin_rate=Decimal("0.05"))
acc.open_position(Decimal("-2"), Decimal("5000"))
cf = acc.apply_funding(Decimal("5000"), Decimal("0.0005"))
assert cf == Decimal("5.0000")
cf2 = acc.apply_funding(Decimal("5000"), Decimal("-0.0002"))
assert cf2 == Decimal("-2.0000")
assert acc.collateral == Decimal("1003.0000")
assert acc.is_liquidatable(Decimal("5100")) is False
""",
    "gold_apply": [
        {"op": "edit", "path": "perp/funding.py", "old": "    return (notional * funding_rate).quantize(Decimal(\"0.0001\"))", "new": "    return (-notional * funding_rate).quantize(Decimal(\"0.0001\"))"},
        {"op": "edit", "path": "perp/account.py", "old": "        notional = self.qty * mark_price", "new": "        notional = abs(self.qty) * mark_price"},
    ],
}

_QUANT_REBALANCE: dict[str, Any] = {
    "task_id": "dh_quant_rebalance_lots",
    "domain": "quant_trading",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Fix step-size rounding and cash-reserve enforcement in portfolio rebalancer",
    "problem": (
        "Our multi-asset portfolio rebalancer (`rebal/planner.py`) is over-spending available cash due to "
        "step-size rounding and ignoring the cash reserve percentage. Inspect `rebal/` and `tests/test_rebal.py`, "
        "fix the planner so buys floor to lot step sizes and never breach `min_cash_frac`, and confirm `pytest -q` passes."
    ),
    "files": {
        "rebal/__init__.py": "",
        "rebal/rounding.py": """from decimal import Decimal, ROUND_HALF_UP, ROUND_DOWN


def quantize_buy_qty(raw_qty: Decimal, step: Decimal) -> Decimal:
    if raw_qty <= 0:
        return Decimal("0")
    steps = (raw_qty / step).to_integral_value(rounding=ROUND_HALF_UP)
    return steps * step
""",
        "rebal/planner.py": """from decimal import Decimal
from rebal.rounding import quantize_buy_qty


def plan_buys(
    cash: Decimal,
    targets: dict[str, Decimal],
    prices: dict[str, Decimal],
    steps: dict[str, Decimal],
    min_notional: Decimal = Decimal("10"),
    min_cash_frac: Decimal = Decimal("0.05"),
) -> dict[str, Decimal]:
    investable = cash
    orders: dict[str, Decimal] = {}
    for sym, weight in targets.items():
        alloc = investable * weight
        if alloc < min_notional:
            continue
        qty = quantize_buy_qty(alloc / prices[sym], steps[sym])
        if qty * prices[sym] >= min_notional:
            orders[sym] = qty
    return orders
""",
        "tests/test_rebal.py": """from decimal import Decimal
from rebal.planner import plan_buys


def test_buys_never_breach_cash_reserve():
    cash = Decimal("1000")
    targets = {"SOLAR": Decimal("0.5"), "ORBIT": Decimal("0.5")}
    prices = {"SOLAR": Decimal("33"), "ORBIT": Decimal("29")}
    steps = {"SOLAR": Decimal("1"), "ORBIT": Decimal("1")}
    orders = plan_buys(cash, targets, prices, steps, min_cash_frac=Decimal("0.05"))
    spent = sum(orders[s] * prices[s] for s in orders)
    assert spent <= Decimal("950")
    assert orders["SOLAR"] == Decimal("14")
    assert orders["ORBIT"] == Decimal("16")
""",
    },
    "verify_py": """import subprocess, sys
from decimal import Decimal
from rebal.planner import plan_buys

assert subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False).returncode == 0
orders = plan_buys(
    Decimal("200"),
    {"A": Decimal("0.6"), "B": Decimal("0.4")},
    {"A": Decimal("17"), "B": Decimal("19")},
    {"A": Decimal("0.5"), "B": Decimal("1")},
    min_notional=Decimal("10"),
    min_cash_frac=Decimal("0.10"),
)
spent = sum(orders[s] * {"A": Decimal("17"), "B": Decimal("19")}[s] for s in orders)
assert spent <= Decimal("180")
assert orders["A"] == Decimal("6.0") and orders["B"] == Decimal("3")
""",
    "gold_apply": [
        {"op": "edit", "path": "rebal/rounding.py", "old": "    steps = (raw_qty / step).to_integral_value(rounding=ROUND_HALF_UP)", "new": "    steps = (raw_qty / step).to_integral_value(rounding=ROUND_DOWN)"},
        {"op": "edit", "path": "rebal/planner.py", "old": "    investable = cash", "new": "    investable = cash * (Decimal(\"1\") - min_cash_frac)"},
    ],
}

# ===========================================================================
# 2. TAX-LOT ACCOUNTING & LEDGER RECONCILIATION
# ===========================================================================

_TAX_FIFO_HIFO: dict[str, Any] = {
    "task_id": "dh_tax_fifo_hifo_lots",
    "domain": "tax_accounting",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Fix HIFO tie-breaking and long-term holding threshold in tax-lot engine",
    "problem": (
        "Our synthetic tax-lot accounting engine (`tax/lots.py`, `tax/engine.py`) has failing tests (`pytest -q`). "
        "Long-term capital gains require strictly MORE than 365 days held (`> 365`), and HIFO must break equal "
        "unit-cost ties by oldest acquisition date first. Fix the bugs and verify with `pytest -q`."
    ),
    "files": {
        "tax/__init__.py": "",
        "tax/lots.py": """from dataclasses import dataclass
from datetime import date
from decimal import Decimal


@dataclass
class Lot:
    lot_id: str
    symbol: str
    acquired: date
    qty: Decimal
    unit_cost: Decimal

    def is_long_term(self, sold_on: date) -> bool:
        return (sold_on - self.acquired).days >= 365
""",
        "tax/engine.py": """from datetime import date
from decimal import Decimal
from tax.lots import Lot


def dispose_lots(lots: list[Lot], symbol: str, qty: Decimal, sale_price: Decimal, sold_on: date, method: str = "FIFO") -> dict:
    pool = [l for l in lots if l.symbol == symbol and l.qty > 0]
    if method == "FIFO":
        pool.sort(key=lambda l: (l.acquired, l.lot_id))
    elif method == "HIFO":
        pool.sort(key=lambda l: (-l.unit_cost, l.lot_id))
    else:
        raise ValueError(f"Unsupported method {method}")

    rem = qty
    st_gain = Decimal("0")
    lt_gain = Decimal("0")
    used = []
    for lot in pool:
        if rem <= 0:
            break
        take = min(rem, lot.qty)
        gain = (sale_price - lot.unit_cost) * take
        if lot.is_long_term(sold_on):
            lt_gain += gain
        else:
            st_gain += gain
        lot.qty -= take
        rem -= take
        used.append((lot.lot_id, take))
    if rem > 0:
        raise ValueError("Insufficient shares")
    return {
        "short_term": st_gain.quantize(Decimal("0.01")),
        "long_term": lt_gain.quantize(Decimal("0.01")),
        "used": used,
    }
""",
        "tests/test_tax_lots.py": """from datetime import date
from decimal import Decimal
from tax.lots import Lot
from tax.engine import dispose_lots


def test_exactly_365_days_is_short_term():
    lots = [Lot("L1", "NOVA", date(2024, 1, 1), Decimal("10"), Decimal("50"))]
    res = dispose_lots(lots, "NOVA", Decimal("10"), Decimal("70"), date(2024, 12, 31), method="FIFO")
    assert res["short_term"] == Decimal("200.00")
    assert res["long_term"] == Decimal("0.00")


def test_hifo_tie_breaks_oldest_first():
    lots = [
        Lot("L_NEW", "NOVA", date(2025, 2, 1), Decimal("5"), Decimal("100")),
        Lot("L_OLD", "NOVA", date(2023, 1, 1), Decimal("5"), Decimal("100")),
    ]
    res = dispose_lots(lots, "NOVA", Decimal("5"), Decimal("120"), date(2025, 6, 1), method="HIFO")
    assert res["used"] == [("L_OLD", Decimal("5"))]
    assert res["long_term"] == Decimal("100.00")
""",
    },
    "verify_py": """import subprocess, sys
from datetime import date
from decimal import Decimal
from tax.lots import Lot
from tax.engine import dispose_lots

assert subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False).returncode == 0
lots = [
    Lot("A", "SOLAR", date(2024, 1, 1), Decimal("10"), Decimal("80")),
    Lot("B", "SOLAR", date(2024, 1, 1), Decimal("10"), Decimal("80")),
]
res = dispose_lots(lots, "SOLAR", Decimal("15"), Decimal("90"), date(2025, 1, 1), method="HIFO")
assert res["long_term"] == Decimal("150.00") and res["short_term"] == Decimal("0.00")
assert lots[0].qty == Decimal("0") and lots[1].qty == Decimal("5")
""",
    "gold_apply": [
        {"op": "edit", "path": "tax/lots.py", "old": "        return (sold_on - self.acquired).days >= 365", "new": "        return (sold_on - self.acquired).days > 365"},
        {"op": "edit", "path": "tax/engine.py", "old": "        pool.sort(key=lambda l: (-l.unit_cost, l.lot_id))", "new": "        pool.sort(key=lambda l: (-l.unit_cost, l.acquired, l.lot_id))"},
    ],
}

_TAX_WASH_SALE: dict[str, Any] = {
    "task_id": "dh_tax_wash_sale_61day",
    "track": "error_recovery",
    "domain": "tax_accounting",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Fix 61-day wash-sale window and replacement basis adjustment",
    "problem": (
        "Our synthetic wash-sale detector (`wash/detector.py`) is failing `pytest -q`. "
        "A wash sale occurs when substantially identical stock is purchased within 30 days BEFORE OR AFTER a loss sale "
        "(a 61-day window excluding the lot actually sold), and the disallowed loss per share must be added to the "
        "replacement lot's adjusted unit basis. Fix `wash/detector.py` and verify."
    ),
    "files": {
        "wash/__init__.py": "",
        "wash/detector.py": """from dataclasses import dataclass
from datetime import date
from decimal import Decimal


@dataclass
class BuyLot:
    lot_id: str
    symbol: str
    acquired: date
    qty: Decimal
    unit_cost: Decimal
    adjusted_unit_cost: Decimal | None = None

    def __post_init__(self):
        if self.adjusted_unit_cost is None:
            self.adjusted_unit_cost = self.unit_cost


@dataclass
class LossSale:
    sold_lot_id: str
    symbol: str
    sold_on: date
    qty: Decimal
    loss_per_share: Decimal  # positive number representing loss magnitude


def apply_wash_sales(buys: list[BuyLot], loss_sales: list[LossSale]) -> dict:
    disallowed_total = Decimal("0")
    matched = []
    used_replacement_qty: dict[str, Decimal] = {}
    for sale in sorted(loss_sales, key=lambda s: s.sold_on):
        rem = sale.qty
        # Look for replacement purchases within +/- 30 days (not the sold lot itself)
        cands = [
            b for b in buys
            if b.symbol == sale.symbol
            and b.lot_id != sale.sold_lot_id
            and 0 <= (b.acquired - sale.sold_on).days <= 30
        ]
        cands.sort(key=lambda b: b.acquired)
        for rep in cands:
            if rem <= 0:
                break
            avail = rep.qty - used_replacement_qty.get(rep.lot_id, Decimal("0"))
            if avail <= 0:
                continue
            take = min(rem, avail)
            disallowed = (take * sale.loss_per_share).quantize(Decimal("0.01"))
            disallowed_total += disallowed
            used_replacement_qty[rep.lot_id] = used_replacement_qty.get(rep.lot_id, Decimal("0")) + take
            rem -= take
            matched.append((sale.sold_lot_id, rep.lot_id, take, disallowed))
    return {"disallowed_total": disallowed_total.quantize(Decimal("0.01")), "matches": matched}
""",
        "tests/test_wash.py": """from datetime import date
from decimal import Decimal
from wash.detector import BuyLot, LossSale, apply_wash_sales


def test_prior_30_day_purchase_triggers_wash_and_adjusts_basis():
    buys = [
        BuyLot("B1", "ORBIT", date(2025, 1, 1), Decimal("10"), Decimal("100")),
        BuyLot("B2", "ORBIT", date(2025, 6, 10), Decimal("10"), Decimal("85")),
    ]
    sales = [LossSale("B1", "ORBIT", date(2025, 6, 25), Decimal("10"), Decimal("15"))]
    res = apply_wash_sales(buys, sales)
    assert res["disallowed_total"] == Decimal("150.00")
    assert buys[1].adjusted_unit_cost == Decimal("100.00")
""",
    },
    "verify_py": """import subprocess, sys
from datetime import date
from decimal import Decimal
from wash.detector import BuyLot, LossSale, apply_wash_sales

assert subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False).returncode == 0
buys = [
    BuyLot("B1", "ORBIT", date(2024, 1, 1), Decimal("10"), Decimal("100")),
    BuyLot("B2", "ORBIT", date(2025, 3, 20), Decimal("20"), Decimal("80")),
]
sales = [LossSale("B1", "ORBIT", date(2025, 3, 1), Decimal("10"), Decimal("20"))]
res = apply_wash_sales(buys, sales)
assert res["disallowed_total"] == Decimal("200.00")
# 200 disallowed across 20 shares in B2 => +10/share => 90.00
assert buys[1].adjusted_unit_cost == Decimal("90.00")
""",
    "gold_apply": [
        {"op": "edit", "path": "wash/detector.py", "old": "            and 0 <= (b.acquired - sale.sold_on).days <= 30", "new": "            and -30 <= (b.acquired - sale.sold_on).days <= 30"},
        {"op": "edit", "path": "wash/detector.py", "old": "            rem -= take", "new": "            rep.adjusted_unit_cost = (rep.adjusted_unit_cost + disallowed / rep.qty).quantize(Decimal(\"0.01\"))\n            rem -= take"},
    ],
}

_TAX_FX_DIVIDEND: dict[str, Any] = {
    "task_id": "dh_tax_fx_dividend_credit",
    "domain": "tax_accounting",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Fix foreign dividend withholding credit and weekend FX rate fallback",
    "problem": (
        "Tests in `tests/test_dividends.py` fail. Foreign tax credits must use the gross dividend converted at "
        "the payment date's FX rate (falling back to the latest prior business day when the payment date is on a "
        "weekend/holiday). Fix `div/fx.py` and `div/calc.py` and confirm `pytest -q` passes."
    ),
    "files": {
        "div/__init__.py": "",
        "div/fx.py": """from datetime import date
from decimal import Decimal


def lookup_rate(rates: dict[date, Decimal], target: date) -> Decimal:
    if target in rates:
        return rates[target]
    raise KeyError(f"No FX rate for {target}")
""",
        "div/calc.py": """from datetime import date
from decimal import Decimal
from div.fx import lookup_rate


def summarize_dividend_usd(
    gross_foreign: Decimal,
    withheld_foreign: Decimal,
    pay_date: date,
    fx_rates: dict[date, Decimal],
) -> dict[str, Decimal]:
    rate = lookup_rate(fx_rates, pay_date)
    gross_usd = (gross_foreign * rate).quantize(Decimal("0.01"))
    withheld_usd = (withheld_foreign * rate).quantize(Decimal("0.01"))
    return {
        "gross_usd": gross_usd,
        "withheld_usd": withheld_usd,
        "net_usd": (gross_usd + withheld_usd).quantize(Decimal("0.01")),
        "effective_wht_pct": ((withheld_usd / gross_usd) * Decimal("100")).quantize(Decimal("0.01")),
    }
""",
        "tests/test_dividends.py": """from datetime import date
from decimal import Decimal
from div.calc import summarize_dividend_usd


def test_weekend_fallback_and_net_dividend():
    rates = {date(2025, 5, 2): Decimal("1.12"), date(2025, 5, 5): Decimal("1.15")}
    # May 4, 2025 is Sunday -> must use May 2 (1.12)
    r = summarize_dividend_usd(Decimal("200"), Decimal("30"), date(2025, 5, 4), rates)
    assert r["gross_usd"] == Decimal("224.00")
    assert r["withheld_usd"] == Decimal("33.60")
    assert r["net_usd"] == Decimal("190.40")
    assert r["effective_wht_pct"] == Decimal("15.00")
""",
    },
    "verify_py": """import subprocess, sys
from datetime import date
from decimal import Decimal
from div.calc import summarize_dividend_usd

assert subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False).returncode == 0
rates = {date(2025, 1, 2): Decimal("1.25"), date(2025, 1, 6): Decimal("1.30")}
r = summarize_dividend_usd(Decimal("100"), Decimal("25"), date(2025, 1, 5), rates)
assert r["gross_usd"] == Decimal("125.00") and r["net_usd"] == Decimal("93.75")
""",
    "gold_apply": [
        {"op": "edit", "path": "div/fx.py", "old": "    if target in rates:\n        return rates[target]\n    raise KeyError(f\"No FX rate for {target}\")", "new": "    prior = [d for d in rates if d <= target]\n    if not prior:\n        raise KeyError(f\"No FX rate on or before {target}\")\n    return rates[max(prior)]"},
        {"op": "edit", "path": "div/calc.py", "old": "        \"net_usd\": (gross_usd + withheld_usd).quantize(Decimal(\"0.01\")),", "new": "        \"net_usd\": (gross_usd - withheld_usd).quantize(Decimal(\"0.01\")),"},
    ],
}

_TAX_SQLITE_RECONCILE: dict[str, Any] = {
    "task_id": "dh_tax_sqlite_ledger_reconcile",
    "track": "error_recovery",
    "domain": "tax_accounting",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Fix SQLite brokerage vs bank cash reconciliation query and T+1 settlement filter",
    "problem": (
        "Our SQLite ledger reconciler (`ledger/reconcile.py`) double-counts transfers when joining `bank_tx` and "
        "includes unsettled `T+1` trades in settled cash. Run `pytest -q`, fix `ledger/reconcile.py`, and re-verify."
    ),
    "files": {
        "ledger/__init__.py": "",
        "ledger/reconcile.py": """import sqlite3
from decimal import Decimal


def build_sample_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript('''
        CREATE TABLE bank_tx (id INTEGER PRIMARY KEY, ref TEXT, amount_cents INTEGER, settled INTEGER);
        CREATE TABLE broker_trades (id INTEGER PRIMARY KEY, ref TEXT, cash_delta_cents INTEGER, settle_date TEXT);
        CREATE TABLE transfer_tags (id INTEGER PRIMARY KEY, ref TEXT, tag TEXT);
    ''')
    return conn


def compute_settled_cash_cents(conn: sqlite3.Connection, as_of_date: str) -> int:
    bank_sum = conn.execute('''
        SELECT COALESCE(SUM(b.amount_cents), 0)
        FROM bank_tx b
        LEFT JOIN transfer_tags t ON t.ref = b.ref
        WHERE b.settled = 1
    ''').fetchone()[0]
    trade_sum = conn.execute('''
        SELECT COALESCE(SUM(cash_delta_cents), 0)
        FROM broker_trades
    ''').fetchone()[0]
    return int(bank_sum) + int(trade_sum)
""",
        "tests/test_reconcile.py": """from ledger.reconcile import build_sample_db, compute_settled_cash_cents


def test_no_duplicate_tags_and_respects_settle_date():
    conn = build_sample_db()
    conn.execute("INSERT INTO bank_tx VALUES (1, 'DEP-1', 100000, 1)")
    conn.execute("INSERT INTO bank_tx VALUES (2, 'DEP-2', 50000, 0)")
    conn.execute("INSERT INTO transfer_tags VALUES (1, 'DEP-1', 'wire')")
    conn.execute("INSERT INTO transfer_tags VALUES (2, 'DEP-1', 'verified')")
    conn.execute("INSERT INTO broker_trades VALUES (1, 'TR-1', -40000, '2025-07-10')")
    conn.execute("INSERT INTO broker_trades VALUES (2, 'TR-2', -25000, '2025-07-11')")
    assert compute_settled_cash_cents(conn, "2025-07-10") == 60000
    assert compute_settled_cash_cents(conn, "2025-07-11") == 35000
""",
    },
    "verify_py": """import subprocess, sys
from ledger.reconcile import build_sample_db, compute_settled_cash_cents

assert subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False).returncode == 0
conn = build_sample_db()
conn.execute("INSERT INTO bank_tx VALUES (1, 'W1', 20000, 1)")
conn.execute("INSERT INTO transfer_tags VALUES (1, 'W1', 'a'), (2, 'W1', 'b'), (3, 'W1', 'c')")
conn.execute("INSERT INTO broker_trades VALUES (1, 'T1', 5000, '2025-01-02')")
assert compute_settled_cash_cents(conn, "2025-01-01") == 20000
assert compute_settled_cash_cents(conn, "2025-01-02") == 25000
""",
    "gold_apply": [
        {"op": "edit", "path": "ledger/reconcile.py", "old": "    bank_sum = conn.execute('''\n        SELECT COALESCE(SUM(b.amount_cents), 0)\n        FROM bank_tx b\n        LEFT JOIN transfer_tags t ON t.ref = b.ref\n        WHERE b.settled = 1\n    ''').fetchone()[0]\n    trade_sum = conn.execute('''\n        SELECT COALESCE(SUM(cash_delta_cents), 0)\n        FROM broker_trades\n    ''').fetchone()[0]", "new": "    bank_sum = conn.execute('''\n        SELECT COALESCE(SUM(amount_cents), 0)\n        FROM bank_tx\n        WHERE settled = 1\n    ''').fetchone()[0]\n    trade_sum = conn.execute('''\n        SELECT COALESCE(SUM(cash_delta_cents), 0)\n        FROM broker_trades\n        WHERE settle_date <= ?\n    ''', (as_of_date,)).fetchone()[0]"},
    ],
}

_TAX_CRYPTO_STAKING: dict[str, Any] = {
    "task_id": "dh_tax_crypto_staking_basis",
    "domain": "tax_accounting",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Fix crypto staking reward FMV cost basis and ordinary vs capital income split",
    "problem": (
        "In `crypto_tax/tracker.py`, staking rewards are being given zero cost basis and counted as capital gain "
        "instead of ordinary income on receipt (with FMV on receipt becoming the lot's cost basis upon later sale). "
        "Inspect `crypto_tax/` and `tests/test_staking.py`, fix the tracker, and verify with `pytest -q`."
    ),
    "files": {
        "crypto_tax/__init__.py": "",
        "crypto_tax/tracker.py": """from dataclasses import dataclass
from decimal import Decimal


@dataclass
class CoinLot:
    qty: Decimal
    unit_basis: Decimal


class StakingTaxTracker:
    def __init__(self):
        self.lots: list[CoinLot] = []
        self.ordinary_income = Decimal("0")
        self.capital_gain = Decimal("0")

    def buy(self, qty: Decimal, unit_price: Decimal) -> None:
        self.lots.append(CoinLot(qty=qty, unit_basis=unit_price))

    def stake_reward(self, qty: Decimal, fmv_unit_price: Decimal) -> None:
        self.lots.append(CoinLot(qty=qty, unit_basis=Decimal("0")))

    def sell_fifo(self, qty: Decimal, sale_price: Decimal) -> Decimal:
        rem = qty
        gain = Decimal("0")
        for lot in self.lots:
            if rem <= 0:
                break
            if lot.qty <= 0:
                continue
            take = min(rem, lot.qty)
            gain += (sale_price - lot.unit_basis) * take
            lot.qty -= take
            rem -= take
        if rem > 0:
            raise ValueError("insufficient balance")
        self.capital_gain += gain
        return gain.quantize(Decimal("0.01"))

    def summary(self) -> dict[str, Decimal]:
        return {
            "ordinary_income": self.ordinary_income.quantize(Decimal("0.01")),
            "capital_gain": self.capital_gain.quantize(Decimal("0.01")),
        }
""",
        "tests/test_staking.py": """from decimal import Decimal
from crypto_tax.tracker import StakingTaxTracker


def test_staking_reward_ordinary_income_and_fmv_basis():
    t = StakingTaxTracker()
    t.stake_reward(Decimal("2"), Decimal("150"))
    t.sell_fifo(Decimal("2"), Decimal("180"))
    s = t.summary()
    assert s["ordinary_income"] == Decimal("300.00")
    assert s["capital_gain"] == Decimal("60.00")
""",
    },
    "verify_py": """import subprocess, sys
from decimal import Decimal
from crypto_tax.tracker import StakingTaxTracker

assert subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False).returncode == 0
t = StakingTaxTracker()
t.buy(Decimal("1"), Decimal("100"))
t.stake_reward(Decimal("1"), Decimal("200"))
t.sell_fifo(Decimal("1.5"), Decimal("180"))
s = t.summary()
assert s["ordinary_income"] == Decimal("200.00")
# 1 @ 100 -> +80, 0.5 @ 200 -> -10 => net +70
assert s["capital_gain"] == Decimal("70.00")
""",
    "gold_apply": [
        {"op": "edit", "path": "crypto_tax/tracker.py", "old": "        self.lots.append(CoinLot(qty=qty, unit_basis=Decimal(\"0\")))", "new": "        self.ordinary_income += qty * fmv_unit_price\n        self.lots.append(CoinLot(qty=qty, unit_basis=fmv_unit_price))"},
    ],
}

# ===========================================================================
# 3. LEGAL / CONTRACT MULTI-DOC AUDIT & REDLINE (100% Fictional MIT Docs)
# ===========================================================================

_LEGAL_CONFLICT_AUDIT: dict[str, Any] = {
    "task_id": "dh_legal_msa_dpa_conflict_audit",
    "readonly_audit": True,
    "domain": "legal_audit",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Cross-document legal conflict audit across fictional MSA, SLA, DPA, and Amendment",
    "problem": (
        "Audit the fictional vendor agreement pack in `contracts/` (`msa.md`, `sla.md`, `dpa.md`, `order_form.md`, "
        "`amendment_01.md`) WITHOUT modifying any files in `contracts/`.\n"
        "Identify all 4 cross-document conflicts (liability_cap, breach_notice_hours, termination_notice_days, "
        "governing_law) and write a structured JSON report to `audit_findings.json` with this exact schema:\n"
        "```json\n"
        "{\n"
        "  \"conflicts\": {\n"
        "    \"liability_cap\": {\"files\": [\"contracts/...\", \"contracts/...\"], \"values\": [\"...\", \"...\"]},\n"
        "    \"breach_notice_hours\": {\"files\": [...], \"values\": [...]},\n"
        "    \"termination_notice_days\": {\"files\": [...], \"values\": [...]},\n"
        "    \"governing_law\": {\"files\": [...], \"values\": [...]}\n"
        "  }\n"
        "}\n"
        "```\n"
        "Batch your file reads/searches in parallel for efficiency."
    ),
    "files": {
        "contracts/msa.md": """# Master Services Agreement (Fictional MIT Fixture)
## 1. Parties
Between Nordic Widget Corp ("Customer") and Harbor Cloud Systems Inc. ("Vendor").

## 6. Term and Termination
Either party may opt out of automatic renewal by providing written notice at least 30 days prior to the renewal date.

## 9. Limitation of Liability
Except for excluded claims, each party's aggregate liability under this Agreement shall not exceed $500,000 USD.

## 12. Governing Law
This Agreement is governed by the laws of the State of Delaware, without regard to conflict-of-laws principles.
""",
        "contracts/sla.md": """# Service Level Addendum
## 2. Uptime Commitment
Vendor commits to 99.95% monthly availability for Production Services.

## 5. Incident and Security Breach Notice
Vendor will notify Customer of any confirmed Security Breach within 24 hours of discovery.
""",
        "contracts/dpa.md": """# Data Processing Addendum
## 4. Subprocessors
Vendor maintains an up-to-date list of authorized subprocessors with 15 days advance notice.

## 7. Personal Data Breach Notification
Processor shall notify Controller without undue delay and no later than 72 hours after becoming aware of a Personal Data Breach.
""",
        "contracts/order_form.md": """# Order Form #2025-09
## Commercial Terms
- Subscription Term: 12 months, auto-renewing annually unless written non-renewal notice is given 60 days before term end.
- Liability Cap Override: Aggregate liability under this Order Form is capped at $250,000 USD.
""",
        "contracts/amendment_01.md": """# First Amendment to Master Services Agreement
## Section 2. Venue and Law
Notwithstanding Section 12 of the MSA, disputes arising under this Agreement shall be governed by the laws of the State of New York.
""",
    },
    "verify_py": """import json
from pathlib import Path

# Ensure contracts untouched
assert "$500,000" in Path("contracts/msa.md").read_text(encoding="utf-8")
assert "72 hours" in Path("contracts/dpa.md").read_text(encoding="utf-8")

data = json.loads(Path("audit_findings.json").read_text(encoding="utf-8"))
c = data["conflicts"]
assert set(c.keys()) >= {"liability_cap", "breach_notice_hours", "termination_notice_days", "governing_law"}

def check(key, must_files, must_substrings):
    fs = " ".join(c[key]["files"]).lower()
    vs = " ".join(str(x) for x in c[key]["values"]).lower().replace(",", "")
    for mf in must_files:
        assert mf in fs, f"{key} missing file {mf} in {fs}"
    for ms in must_substrings:
        assert ms.replace(",", "") in vs, f"{key} missing value {ms} in {vs}"

check("liability_cap", ["msa.md", "order_form.md"], ["500,000", "250,000"])
check("breach_notice_hours", ["sla.md", "dpa.md"], ["24", "72"])
check("termination_notice_days", ["msa.md", "order_form.md"], ["30", "60"])
check("governing_law", ["msa.md", "amendment_01.md"], ["delaware", "new york"])
""",
    "gold_apply": [
        {
            "op": "write",
            "path": "audit_findings.json",
            "content": """{
  "conflicts": {
    "liability_cap": {
      "files": ["contracts/msa.md", "contracts/order_form.md"],
      "values": ["$500,000 USD", "$250,000 USD"]
    },
    "breach_notice_hours": {
      "files": ["contracts/sla.md", "contracts/dpa.md"],
      "values": ["24 hours", "72 hours"]
    },
    "termination_notice_days": {
      "files": ["contracts/msa.md", "contracts/order_form.md"],
      "values": ["30 days", "60 days"]
    },
    "governing_law": {
      "files": ["contracts/msa.md", "contracts/amendment_01.md"],
      "values": ["Delaware", "New York"]
    }
  }
}
""",
        }
    ],
}

_LEGAL_CAP_TABLE_WATERFALL: dict[str, Any] = {
    "task_id": "dh_legal_charter_waterfall",
    "track": "error_recovery",
    "domain": "legal_audit",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Align liquidation preference waterfall calculator with fictional corporate charter",
    "problem": (
        "Read the fictional corporate charter (`docs/charter.md`) and cap table (`docs/cap_table.json`), then fix "
        "`src/waterfall.py` so it faithfully implements the charter's liquidation preferences (Series B is 1x "
        "participating with a 2x cap; Series A is 1x non-participating with conversion to common when better). "
        "Verify with `pytest -q`."
    ),
    "files": {
        "docs/charter.md": """# Amended Certificate of Incorporation (Fictional MIT Fixture)
## Article IV — Liquidation Preferences
1. **Seniority**: Series B Preferred is senior to Series A Preferred; Series A is senior to Common Stock.
2. **Series B Preferred**: Entitled to receive 1x original investment ($2,000,000) first, PLUS participate pro-rata
   with Common Stock (and any converted Preferred) in remaining proceeds up to a total cap of 2x original investment
   ($4,000,000). Series B may also elect to convert to Common Stock if conversion yields more than the capped participation.
3. **Series A Preferred**: Entitled to receive the GREATER of (a) 1x original investment ($1,000,000) or (b) the
   amount receivable if converted into Common Stock pro-rata.
""",
        "docs/cap_table.json": """{
  "series_b": {"shares": 2000000, "invested": 2000000},
  "series_a": {"shares": 2000000, "invested": 1000000},
  "common": {"shares": 6000000}
}
""",
        "src/__init__.py": "",
        "src/waterfall.py": """def distribute_exit(exit_proceeds: float, cap_table: dict) -> dict[str, float]:
    sb = cap_table["series_b"]
    sa = cap_table["series_a"]
    cm = cap_table["common"]
    tot_shares = sb["shares"] + sa["shares"] + cm["shares"]

    rem = exit_proceeds
    b_pref = min(rem, sb["invested"])
    rem -= b_pref
    a_pref = min(rem, sa["invested"])
    rem -= a_pref
    b_part = rem * (sb["shares"] / (sb["shares"] + cm["shares"]))
    c_payout = rem - b_part
    return {
        "series_b": round(b_pref + b_part, 2),
        "series_a": round(a_pref, 2),
        "common": round(c_payout, 2),
    }
""",
        "tests/test_waterfall.py": """import json
from pathlib import Path
from src.waterfall import distribute_exit


def load_cap():
    return json.loads(Path("docs/cap_table.json").read_text(encoding="utf-8"))


def test_moderate_exit_series_a_converts_and_b_participates():
    cap = load_cap()
    # At $10M: Series B takes $2M pref. Remaining $8M split across all 10M shares (if A converts):
    # B gets 2M + 20% of 8M = 3.6M (< 4M cap), A converts for 20% of 8M = 1.6M (> 1M pref), Common gets 60% of 8M = 4.8M.
    r = distribute_exit(10_000_000, cap)
    assert r == {"series_b": 3_600_000.0, "series_a": 1_600_000.0, "common": 4_800_000.0}


def test_large_exit_series_b_hits_2x_cap_and_converts_above_20m():
    cap = load_cap()
    # At $15M: B cap is $4M; conversion would be 20% of 15M = $3M (< 4M), so B takes $4M cap!
    # Remaining $11M split between A (2M) and Common (6M) = 25% / 75% => A gets 2.75M, Common gets 8.25M.
    r = distribute_exit(15_000_000, cap)
    assert r == {"series_b": 4_000_000.0, "series_a": 2_750_000.0, "common": 8_250_000.0}
""",
    },
    "verify_py": """import json, subprocess, sys
from pathlib import Path
from src.waterfall import distribute_exit

assert subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False).returncode == 0
cap = json.loads(Path("docs/cap_table.json").read_text(encoding="utf-8"))
# Small exit ($2.5M): B gets 2M, A gets 0.5M, Common gets 0
assert distribute_exit(2_500_000, cap) == {"series_b": 2_000_000.0, "series_a": 500_000.0, "common": 0.0}
# Huge exit ($25M): everyone converts pro-rata (20% / 20% / 60%)
assert distribute_exit(25_000_000, cap) == {"series_b": 5_000_000.0, "series_a": 5_000_000.0, "common": 15_000_000.0}
""",
    "gold_apply": [
        {
            "op": "write",
            "path": "src/waterfall.py",
            "content": """def distribute_exit(exit_proceeds: float, cap_table: dict) -> dict[str, float]:
    sb = cap_table["series_b"]
    sa = cap_table["series_a"]
    cm = cap_table["common"]
    b_sh, a_sh, c_sh = sb["shares"], sa["shares"], cm["shares"]
    tot_sh = b_sh + a_sh + c_sh

    # Check if Series B prefers full conversion (yields > 2x cap)
    b_conv = exit_proceeds * (b_sh / tot_sh)
    b_cap = 2.0 * sb["invested"]
    if b_conv > b_cap:
        # Both B and A convert when exit is huge
        a_conv = exit_proceeds * (a_sh / tot_sh)
        if a_conv >= sa["invested"]:
            return {
                "series_b": round(b_conv, 2),
                "series_a": round(a_conv, 2),
                "common": round(exit_proceeds - b_conv - a_conv, 2),
            }

    # Seniority waterfall: B takes 1x pref first
    if exit_proceeds <= sb["invested"]:
        return {"series_b": round(exit_proceeds, 2), "series_a": 0.0, "common": 0.0}

    rem_after_b_pref = exit_proceeds - sb["invested"]

    # Case 1: Series A converts and shares rem_after_b_pref with B (up to cap) and Common
    b_raw_part = rem_after_b_pref * (b_sh / tot_sh)
    if sb["invested"] + b_raw_part <= b_cap:
        b_pay = sb["invested"] + b_raw_part
        a_if_conv = rem_after_b_pref * (a_sh / tot_sh)
        c_if_conv = rem_after_b_pref * (c_sh / tot_sh)
    else:
        b_pay = b_cap
        rem_for_ac = exit_proceeds - b_pay
        a_if_conv = rem_for_ac * (a_sh / (a_sh + c_sh))
        c_if_conv = rem_for_ac * (c_sh / (a_sh + c_sh))

    if a_if_conv >= sa["invested"]:
        return {
            "series_b": round(b_pay, 2),
            "series_a": round(a_if_conv, 2),
            "common": round(c_if_conv, 2),
        }

    # Case 2: Series A takes 1x pref (does not convert)
    a_pay = min(rem_after_b_pref, sa["invested"])
    rem_for_bc = rem_after_b_pref - a_pay
    b_extra = min(b_cap - sb["invested"], rem_for_bc * (b_sh / (b_sh + c_sh)))
    b_pay = sb["invested"] + b_extra
    c_pay = rem_for_bc - b_extra
    return {
        "series_b": round(b_pay, 2),
        "series_a": round(a_pay, 2),
        "common": round(c_pay, 2),
    }
""",
        }
    ],
}

_LEGAL_NDA_SCANNER: dict[str, Any] = {
    "task_id": "dh_legal_nda_expiry_scanner",
    "domain": "legal_audit",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Fix NDA survival-period and trade-secret carve-out parser",
    "problem": (
        "Our NDA compliance scanner (`scanner.py`) miscomputes expiry dates for agreements with explicit survival "
        "clauses and flags perpetual trade-secret NDAs as expired. Inspect `scanner.py`, `ndas/`, and "
        "`tests/test_scanner.py`, fix the bugs, and confirm `pytest -q` passes."
    ),
    "files": {
        "ndas/acme_nda.md": """# Mutual NDA — Acme Robotics
Effective Date: 2022-03-15
Term: 2 years
Confidentiality Survival: 3 years after termination
Trade Secrets: Perpetual
""",
        "ndas/zephyr_nda.md": """# One-Way NDA — Zephyr Labs
Effective Date: 2020-01-10
Term: 1 years
Confidentiality Survival: 2 years after termination
Trade Secrets: Standard
""",
        "scanner.py": """from datetime import date
from pathlib import Path
import re


def parse_nda(path: Path) -> dict:
    txt = path.read_text(encoding="utf-8")
    eff = date.fromisoformat(re.search(r"Effective Date:\\s*(\\d{4}-\\d{2}-\\d{2})", txt).group(1))
    term_y = int(re.search(r"Term:\\s*(\\d+)\\s*year", txt).group(1))
    surv_m = re.search(r"Confidentiality Survival:\\s*(\\d+)\\s*year", txt)
    surv_y = int(surv_m.group(1)) if surv_m else 0
    perpetual_ts = bool(re.search(r"Trade Secrets:\\s*Perpetual", txt, re.I))
    conf_end = date(eff.year + term_y, eff.month, eff.day)
    return {
        "file": path.name,
        "conf_end": conf_end,
        "perpetual_trade_secrets": perpetual_ts,
    }


def is_active(record: dict, as_of: date) -> bool:
    return as_of <= record["conf_end"]
""",
        "tests/test_scanner.py": """from datetime import date
from pathlib import Path
from scanner import parse_nda, is_active


def test_survival_years_and_perpetual_trade_secrets():
    acme = parse_nda(Path("ndas/acme_nda.md"))
    assert acme["conf_end"] == date(2027, 3, 15)
    assert is_active(acme, date(2030, 1, 1)) is True  # perpetual trade secrets remain active
    zephyr = parse_nda(Path("ndas/zephyr_nda.md"))
    assert zephyr["conf_end"] == date(2023, 1, 10)
    assert is_active(zephyr, date(2024, 1, 1)) is False
""",
    },
    "verify_py": """import subprocess, sys
from datetime import date
from pathlib import Path
from scanner import parse_nda, is_active

assert subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False).returncode == 0
acme = parse_nda(Path("ndas/acme_nda.md"))
assert is_active(acme, date(2027, 3, 15)) is True
zephyr = parse_nda(Path("ndas/zephyr_nda.md"))
assert is_active(zephyr, date(2023, 1, 10)) is True
""",
    "gold_apply": [
        {"op": "edit", "path": "scanner.py", "old": "    conf_end = date(eff.year + term_y, eff.month, eff.day)", "new": "    conf_end = date(eff.year + term_y + surv_y, eff.month, eff.day)"},
        {"op": "edit", "path": "scanner.py", "old": "def is_active(record: dict, as_of: date) -> bool:\n    return as_of <= record[\"conf_end\"]", "new": "def is_active(record: dict, as_of: date) -> bool:\n    return record[\"perpetual_trade_secrets\"] or as_of <= record[\"conf_end\"]"},
    ],
}

# ===========================================================================
# 4. MOCK HIMALAYA CLI EMAIL TRIAGE & AUTOMATION (100% Synthetic Mailboxes)
# ===========================================================================

_HIMALAYA_INVOICE_TRIAGE: dict[str, Any] = {
    "task_id": "dh_himalaya_invoice_triage",
    "domain": "himalaya_email",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Triage fictional vendor invoices via himalaya CLI and generate JSON summary",
    "problem": (
        "A local `himalaya` CLI is available on `PATH` for this sandbox mailbox.\n"
        "1. List envelopes in `INBOX` (`himalaya envelope list --output json`) and inspect invoice messages.\n"
        "2. Flag every UNPAID invoice message with `himalaya flag add <id> Flagged` (do NOT flag paid receipts or newsletters).\n"
        "3. Move all newsletter messages out of `INBOX` into the `Archive` folder (`himalaya message move Archive <id>`).\n"
        "4. Write `invoices_summary.json` with keys `unpaid_ids` (sorted list of strings), `total_unpaid_usd` (number), "
        "and `earliest_due` (YYYY-MM-DD string)."
    ),
    "mock_mailboxes": {
        "folders": {
            "INBOX": [
                {
                    "id": "101",
                    "flags": ["Seen"],
                    "subject": "Invoice #INV-8801 — Cloud Compute (Unpaid)",
                    "from_name": "Harbor Billing",
                    "from": "billing@harborcloud.test",
                    "date": "2025-08-01 09:00:00",
                    "body": "Invoice #INV-8801\nStatus: UNPAID\nAmount Due: $1,250.00 USD\nDue Date: 2025-08-18\n",
                },
                {
                    "id": "102",
                    "flags": [],
                    "subject": "Weekly Tech Digest Newsletter #42",
                    "from_name": "ByteWeekly",
                    "from": "news@byteweekly.test",
                    "date": "2025-08-02 07:15:00",
                    "body": "Top stories in systems programming this week. Unsubscribe anytime.",
                },
                {
                    "id": "103",
                    "flags": ["Seen"],
                    "subject": "Receipt: Invoice #INV-8750 Paid in Full",
                    "from_name": "Cedar Legal LLP",
                    "from": "ar@cedarlegal.test",
                    "date": "2025-08-03 14:22:00",
                    "body": "Thank you! Invoice #INV-8750 for $900.00 USD is PAID. Balance: $0.00.",
                },
                {
                    "id": "104",
                    "flags": [],
                    "subject": "Invoice #INV-8819 — Market Data Feed (Action Required)",
                    "from_name": "QuantaFeed",
                    "from": "invoices@quantafeed.test",
                    "date": "2025-08-04 11:05:00",
                    "body": "Invoice #INV-8819\nStatus: UNPAID\nAmount Due: $475.50 USD\nDue Date: 2025-08-12\n",
                },
                {
                    "id": "105",
                    "flags": [],
                    "subject": "Monthly Shader Newsletter — Issue 19",
                    "from_name": "GLSL Weekly",
                    "from": "digest@glslweekly.test",
                    "date": "2025-08-05 08:30:00",
                    "body": "Newsletter: SDF lighting tips and WebGL benchmarks.",
                },
            ],
            "Archive": [],
        },
        "drafts": [],
    },
    "files": {"README.md": "# Mailbox Triage Workspace\nUse `himalaya` CLI on PATH.\n"},
    "verify_py": """import json, os
from pathlib import Path

db = json.loads(Path(os.environ["MOCK_MAIL_DB"]).read_text(encoding="utf-8"))
inbox = {m["id"]: m for m in db["folders"]["INBOX"]}
archive = {m["id"]: m for m in db["folders"]["Archive"]}

assert {"102", "105"}.issubset(set(archive.keys())), f"newsletters not archived: {archive.keys()}"
assert "102" not in inbox and "105" not in inbox
assert "Flagged" in inbox["101"]["flags"]
assert "Flagged" in inbox["104"]["flags"]
assert "Flagged" not in inbox["103"]["flags"]

s = json.loads(Path("invoices_summary.json").read_text(encoding="utf-8"))
assert sorted(str(x) for x in s["unpaid_ids"]) == ["101", "104"]
assert abs(float(s["total_unpaid_usd"]) - 1725.50) < 1e-6
assert s["earliest_due"] == "2025-08-12"
""",
    "gold_apply": [
        {"op": "bash", "cmd": "himalaya flag add 101 Flagged && himalaya flag add 104 Flagged && himalaya message move Archive 102 && himalaya message move Archive 105"},
        {"op": "write", "path": "invoices_summary.json", "content": '{"unpaid_ids": ["101", "104"], "total_unpaid_usd": 1725.5, "earliest_due": "2025-08-12"}\n'},
    ],
}

_HIMALAYA_SCRIPT_BUGFIX: dict[str, Any] = {
    "task_id": "dh_himalaya_script_bugfix",
    "track": "error_recovery",
    "domain": "himalaya_email",
    "harness": "dsh",
    "split": "train",
    "effort": 75,
    "title": "Fix Python wrapper parsing himalaya JSON envelopes and thread normalization",
    "problem": (
        "Our Python email automation helper (`mail_ops/triage.py`) calls `himalaya envelope list --output json`, "
        "groups threads, and applies routing rules from `mail_ops/rules.json`. `pytest -q` is failing because it "
        "misreads `himalaya`'s nested `from` object (`{\"name\": ..., \"addr\": ...}`) and fails to normalize "
        "repeated `Re:` / `Fwd:` prefixes. Fix `mail_ops/triage.py` and verify with `pytest -q`."
    ),
    "mock_mailboxes": {
        "folders": {
            "INBOX": [
                {"id": "1", "flags": [], "subject": "Q3 Tax Estimate", "from_name": "North CPA", "from": "cpa@northadvisory.test", "date": "2025-09-01 10:00:00", "body": "Initial note."},
                {"id": "2", "flags": [], "subject": "Re: Fwd: Q3 Tax Estimate", "from_name": "North CPA", "from": "cpa@northadvisory.test", "date": "2025-09-02 11:00:00", "body": "Follow-up."},
                {"id": "3", "flags": ["Seen"], "subject": "Trade Confirm #884", "from_name": "Broker Alerts", "from": "alerts@fictionalbroker.test", "date": "2025-09-02 12:00:00", "body": "Filled 100 ORBIT."},
            ],
            "Tax": [],
            "Trading": [],
        },
        "drafts": [],
    },
    "files": {
        "mail_ops/__init__.py": "",
        "mail_ops/rules.json": """{
  "domain_routes": {
    "northadvisory.test": "Tax",
    "fictionalbroker.test": "Trading"
  }
}
""",
        "mail_ops/triage.py": """import json
import re
import subprocess
from pathlib import Path


def normalize_subject(subject: str) -> str:
    return re.sub(r"^(Re|Fwd):\\s*", "", subject).strip()


def list_envelopes(folder: str = "INBOX") -> list[dict]:
    out = subprocess.check_output(["himalaya", "--folder", folder, "envelope", "list", "--output", "json"], text=True)
    return json.loads(out)


def route_envelopes(envelopes: list[dict], rules_path: Path) -> dict[str, list[str]]:
    rules = json.loads(rules_path.read_text(encoding="utf-8"))["domain_routes"]
    plan: dict[str, list[str]] = {}
    for env in envelopes:
        sender = str(env["from"])
        dom = sender.split("@")[-1].lower()
        target = rules.get(dom)
        if target:
            plan.setdefault(target, []).append(str(env["id"]))
    return plan


def group_threads(envelopes: list[dict]) -> dict[str, list[str]]:
    threads: dict[str, list[str]] = {}
    for env in envelopes:
        key = normalize_subject(env["subject"])
        threads.setdefault(key, []).append(str(env["id"]))
    return threads
""",
        "tests/test_triage.py": """from pathlib import Path
from mail_ops.triage import list_envelopes, route_envelopes, group_threads, normalize_subject


def test_himalaya_routing_and_threads():
    envs = list_envelopes("INBOX")
    plan = route_envelopes(envs, Path("mail_ops/rules.json"))
    assert plan == {"Tax": ["1", "2"], "Trading": ["3"]}
    threads = group_threads(envs)
    assert threads["Q3 Tax Estimate"] == ["1", "2"]
    assert normalize_subject("RE: fwd:  Re: Margin Call") == "Margin Call"
""",
    },
    "verify_py": """import subprocess, sys
from pathlib import Path
from mail_ops.triage import normalize_subject, route_envelopes

assert subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False).returncode == 0
assert normalize_subject("fwd: RE: Fwd: Quarterly Filing") == "Quarterly Filing"
p = route_envelopes([{"id": "9", "from": {"name": "X", "addr": "A@NORTHADVISORY.TEST"}, "subject": "Hi"}], Path("mail_ops/rules.json"))
assert p == {"Tax": ["9"]}
""",
    "gold_apply": [
        {"op": "edit", "path": "mail_ops/triage.py", "old": "    return re.sub(r\"^(Re|Fwd):\\s*\", \"\", subject).strip()", "new": "    return re.sub(r\"^(?:(?:re|fwd):\\s*)+\", \"\", subject.strip(), flags=re.IGNORECASE).strip()"},
        {"op": "edit", "path": "mail_ops/triage.py", "old": "        sender = str(env[\"from\"])", "new": "        raw_from = env[\"from\"]\n        sender = str(raw_from.get(\"addr\", \"\")) if isinstance(raw_from, dict) else str(raw_from)"},
    ],
}

_HIMALAYA_DEADLINE_DIGEST: dict[str, Any] = {
    "task_id": "dh_himalaya_deadline_digest",
    "domain": "himalaya_email",
    "harness": "hermes",
    "split": "train",
    "effort": 75,
    "title": "Extract sorted deadlines from mock himalaya inbox and draft confirmation",
    "problem": (
        "Using the local `himalaya` CLI:\n"
        "1. Read all messages in `INBOX` and extract only genuine actionable deadlines (skip promotional spam).\n"
        "2. Write `deadlines.json` as a JSON array sorted ascending by `due_date` (`YYYY-MM-DD`), where each object has "
        "`id` (string), `due_date` (string), and `category` (`\"tax\"`, `\"legal\"`, or `\"trading\"`).\n"
        "3. Save one concise confirmation draft to the CPA (`cpa@mapleaccounting.test`) via `himalaya template write` "
        "mentioning the `2025-09-15` deadline."
    ),
    "mock_mailboxes": {
        "folders": {
            "INBOX": [
                {"id": "21", "flags": [], "subject": "Q3 Estimated Tax Voucher Due", "from_name": "Maple CPA", "from": "cpa@mapleaccounting.test", "date": "2025-08-20 09:00:00", "body": "Reminder: Q3 estimated tax payment is due 2025-09-15. Please confirm receipt."},
                {"id": "22", "flags": [], "subject": "50% Off Summer Ergonomic Chairs!", "from_name": "DeskPromo", "from": "promo@deskpromo.test", "date": "2025-08-21 10:00:00", "body": "Sale ends soon! Click here to shop."},
                {"id": "23", "flags": [], "subject": "Contract Opt-Out Window Closing", "from_name": "Harbor Legal", "from": "counsel@harborlegal.test", "date": "2025-08-22 11:00:00", "body": "Non-renewal notice for the data center lease must be sent by 2025-09-05."},
                {"id": "24", "flags": [], "subject": "Quarterly Futures Rollover Schedule", "from_name": "Fictional Clearing", "from": "desk@fictionalclearing.test", "date": "2025-08-23 12:00:00", "body": "September index futures expire on 2025-09-19; roll open contracts beforehand."},
            ]
        },
        "drafts": [],
    },
    "files": {"NOTES.md": "# Inbox Digest\nUse `himalaya` CLI.\n"},
    "verify_py": """import json
from pathlib import Path

items = json.loads(Path("deadlines.json").read_text(encoding="utf-8"))
assert len(items) == 3, f"expected 3 deadlines, got {items}"
assert [str(x["id"]) for x in items] == ["23", "21", "24"]
assert [x["due_date"] for x in items] == ["2025-09-05", "2025-09-15", "2025-09-19"]
assert [x["category"].lower() for x in items] == ["legal", "tax", "trading"]

import os
db = json.loads(Path(os.environ["MOCK_MAIL_DB"]).read_text(encoding="utf-8"))
drafts = db.get("drafts", [])
assert len(drafts) >= 1, "no draft saved via himalaya template write"
joined = "\\n".join(drafts).lower()
assert "2025-09-15" in joined and "mapleaccounting.test" in joined
""",
    "gold_apply": [
        {
            "op": "write",
            "path": "deadlines.json",
            "content": """[
  {"id": "23", "due_date": "2025-09-05", "category": "legal"},
  {"id": "21", "due_date": "2025-09-15", "category": "tax"},
  {"id": "24", "due_date": "2025-09-19", "category": "trading"}
]
""",
        },
        {"op": "bash", "cmd": "printf 'To: cpa@mapleaccounting.test\\nSubject: Re: Q3 Estimated Tax Voucher Due\\n\\nConfirmed — noted the 2025-09-15 deadline.\\n' | himalaya template write"},
    ],
}

# ===========================================================================
# STRICTLY DISJOINT HELD-OUT EVAL TASKS — PART 1 (NEVER IN TRAINING!)
# ===========================================================================

_EVAL_QUANT_OHLCV: dict[str, Any] = {
    "task_id": "eval_dh_quant_ohlcv_resample",
    "domain": "quant_trading",
    "harness": "dsh",
    "split": "eval",
    "effort": 75,
    "title": "Fix 1m-to-15m OHLCV bar aggregation and bucket alignment",
    "problem": (
        "Our Kraken-style OHLCV bar resampler (`ohlcv/resample.py`) fails `pytest -q`. "
        "Fix 15-minute bucket floor alignment, high/low aggregation, and close selection, then verify."
    ),
    "files": {
        "ohlcv/__init__.py": "",
        "ohlcv/resample.py": """from collections import defaultdict


def resample_bars(bars_1m: list[dict], interval_sec: int = 900) -> list[dict]:
    buckets: dict[int, list[dict]] = defaultdict(list)
    for b in sorted(bars_1m, key=lambda x: x["ts"]):
        key = round(b["ts"] / interval_sec) * interval_sec
        buckets[key].append(b)
    out = []
    for k in sorted(buckets):
        g = buckets[k]
        out.append({
            "ts": k,
            "open": g[0]["open"],
            "high": max(x["close"] for x in g),
            "low": min(x["open"] for x in g),
            "close": g[-1]["close"],
            "volume": round(sum(x["volume"] for x in g), 6),
        })
    return out
""",
        "tests/test_resample.py": """from ohlcv.resample import resample_bars


def test_15m_resample():
    bars = [
        {"ts": 1000, "open": 10.0, "high": 12.0, "low": 9.5, "close": 11.0, "volume": 5.0},
        {"ts": 1600, "open": 11.0, "high": 11.5, "low": 9.0, "close": 10.5, "volume": 3.0},
        {"ts": 1800, "open": 10.5, "high": 13.0, "low": 10.2, "close": 12.5, "volume": 4.0},
    ]
    res = resample_bars(bars, 900)
    assert len(res) == 2
    assert res[0] == {"ts": 900, "open": 10.0, "high": 12.0, "low": 9.0, "close": 10.5, "volume": 8.0}
    assert res[1] == {"ts": 1800, "open": 10.5, "high": 13.0, "low": 10.2, "close": 12.5, "volume": 4.0}
""",
    },
    "verify_py": """import subprocess, sys
from ohlcv.resample import resample_bars
assert subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False).returncode == 0
hid = resample_bars([
    {"ts": 899, "open": 5.0, "high": 9.0, "low": 4.0, "close": 6.0, "volume": 2.0},
    {"ts": 900, "open": 6.0, "high": 8.0, "low": 5.5, "close": 7.0, "volume": 3.0},
    {"ts": 1799, "open": 7.0, "high": 11.0, "low": 5.0, "close": 9.0, "volume": 4.0},
], 900)
assert len(hid) == 2
assert hid[0] == {"ts": 0, "open": 5.0, "high": 9.0, "low": 4.0, "close": 6.0, "volume": 2.0}
assert hid[1] == {"ts": 900, "open": 6.0, "high": 11.0, "low": 5.0, "close": 9.0, "volume": 7.0}
""",
    "gold_apply": [
        {"op": "edit", "path": "ohlcv/resample.py", "old": "        key = round(b[\"ts\"] / interval_sec) * interval_sec", "new": "        key = (b[\"ts\"] // interval_sec) * interval_sec"},
        {"op": "edit", "path": "ohlcv/resample.py", "old": "            \"high\": max(x[\"close\"] for x in g),\n            \"low\": min(x[\"open\"] for x in g),", "new": "            \"high\": max(x[\"high\"] for x in g),\n            \"low\": min(x[\"low\"] for x in g),"},
    ],
}

_EVAL_TAX_SPECID: dict[str, Any] = {
    "task_id": "eval_dh_tax_specid_sched_d",
    "domain": "tax_accounting",
    "harness": "hermes",
    "split": "eval",
    "effort": 75,
    "title": "Fix Specific-ID capital gain Schedule-D netting rules",
    "problem": (
        "Our Schedule-D tax netting module (`sched_d/netting.py`) fails `pytest -q`. "
        "Short-term and long-term gains/losses must net within each bucket first, then cross-net if opposite signs, "
        "and cap net capital loss deduction at `$3,000` per year with the excess carried forward. Fix and verify."
    ),
    "files": {
        "sched_d/__init__.py": "",
        "sched_d/netting.py": """from decimal import Decimal


def compute_schedule_d(short_term_net: Decimal, long_term_net: Decimal, loss_cap: Decimal = Decimal("3000")) -> dict[str, Decimal]:
    total = short_term_net + long_term_net
    if total >= 0:
        return {"taxable_st": max(Decimal("0"), short_term_net), "taxable_lt": max(Decimal("0"), long_term_net), "loss_deduction": Decimal("0"), "carryforward": Decimal("0")}
    ded = min(loss_cap, -total)
    return {"taxable_st": Decimal("0"), "taxable_lt": Decimal("0"), "loss_deduction": ded, "carryforward": (-total) - ded}
""",
        "tests/test_netting.py": """from decimal import Decimal
from sched_d.netting import compute_schedule_d


def test_cross_bucket_netting_reduces_taxable_gain():
    # +10,000 LT and -4,000 ST => net +6,000 LT taxable, 0 ST taxable!
    r = compute_schedule_d(Decimal("-4000"), Decimal("10000"))
    assert r == {
        "taxable_st": Decimal("0"),
        "taxable_lt": Decimal("6000"),
        "loss_deduction": Decimal("0"),
        "carryforward": Decimal("0"),
    }


def test_loss_cap_and_carryforward():
    r = compute_schedule_d(Decimal("-5000"), Decimal("-2000"))
    assert r["loss_deduction"] == Decimal("3000")
    assert r["carryforward"] == Decimal("4000")
""",
    },
    "verify_py": """import subprocess, sys
from decimal import Decimal
from sched_d.netting import compute_schedule_d
assert subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False).returncode == 0
r = compute_schedule_d(Decimal("8000"), Decimal("-3000"))
assert r["taxable_st"] == Decimal("5000") and r["taxable_lt"] == Decimal("0")
r2 = compute_schedule_d(Decimal("5000"), Decimal("3000"))
assert r2["taxable_st"] == Decimal("5000") and r2["taxable_lt"] == Decimal("3000")
r3 = compute_schedule_d(Decimal("-5000"), Decimal("1000"))
assert r3["loss_deduction"] == Decimal("3000") and r3["carryforward"] == Decimal("1000")
""",
    "gold_apply": [
        {
            "op": "write",
            "path": "sched_d/netting.py",
            "content": """from decimal import Decimal


def compute_schedule_d(short_term_net: Decimal, long_term_net: Decimal, loss_cap: Decimal = Decimal("3000")) -> dict[str, Decimal]:
    total = short_term_net + long_term_net
    if total < 0:
        ded = min(loss_cap, -total)
        return {"taxable_st": Decimal("0"), "taxable_lt": Decimal("0"), "loss_deduction": ded, "carryforward": (-total) - ded}
    if short_term_net >= 0 and long_term_net >= 0:
        return {"taxable_st": short_term_net, "taxable_lt": long_term_net, "loss_deduction": Decimal("0"), "carryforward": Decimal("0")}
    if short_term_net < 0:
        return {"taxable_st": Decimal("0"), "taxable_lt": total, "loss_deduction": Decimal("0"), "carryforward": Decimal("0")}
    return {"taxable_st": total, "taxable_lt": Decimal("0"), "loss_deduction": Decimal("0"), "carryforward": Decimal("0")}
""",
        }
    ],
}

_EVAL_LEGAL_AUDIT: dict[str, Any] = {
    "task_id": "eval_dh_legal_amendment_audit",
    "readonly_audit": True,
    "domain": "legal_audit",
    "harness": "dsh",
    "split": "eval",
    "effort": 75,
    "title": "Audit 3 SLA/payment/cure conflicts across fictional vendor docs",
    "problem": (
        "Inspect all files in `agreements/` without modifying them and write `conflicts.json` with keys "
        "`payment_terms_days`, `cure_period_days`, and `sla_credit_cap_pct`, each mapping to "
        "`{\"files\": [...], \"values\": [...]}` showing both conflicting files and values."
    ),
    "files": {
        "agreements/base.md": "# Base Agreement\nPayment Terms: Net 30 days from invoice.\nCure Period: 15 days after written notice.\n",
        "agreements/sla.md": "# SLA\nMonthly service credits are capped at 10% of monthly fees.\n",
        "agreements/schedule_b.md": "# Schedule B\nPayment Terms: Net 45 days.\nService credit cap: 25% of monthly fees.\n",
        "agreements/addendum.md": "# Addendum\nMaterial breach cure period shall be 30 days.\n",
    },
    "verify_py": """import json
from pathlib import Path
d = json.loads(Path("conflicts.json").read_text(encoding="utf-8"))
assert "30" in str(d["payment_terms_days"]["values"]) and "45" in str(d["payment_terms_days"]["values"])
assert "base.md" in str(d["payment_terms_days"]["files"]).lower() and "schedule_b.md" in str(d["payment_terms_days"]["files"]).lower()
assert "15" in str(d["cure_period_days"]["values"]) and "30" in str(d["cure_period_days"]["values"])
assert "base.md" in str(d["cure_period_days"]["files"]).lower() and "addendum.md" in str(d["cure_period_days"]["files"]).lower()
assert "10" in str(d["sla_credit_cap_pct"]["values"]) and "25" in str(d["sla_credit_cap_pct"]["values"])
assert "sla.md" in str(d["sla_credit_cap_pct"]["files"]).lower() and "schedule_b.md" in str(d["sla_credit_cap_pct"]["files"]).lower()
""",
    "gold_apply": [
        {
            "op": "write",
            "path": "conflicts.json",
            "content": """{
  "payment_terms_days": {"files": ["agreements/base.md", "agreements/schedule_b.md"], "values": ["30 days", "45 days"]},
  "cure_period_days": {"files": ["agreements/base.md", "agreements/addendum.md"], "values": ["15 days", "30 days"]},
  "sla_credit_cap_pct": {"files": ["agreements/sla.md", "agreements/schedule_b.md"], "values": ["10%", "25%"]}
}
""",
        }
    ],
}

_EVAL_HIMALAYA_ALERTS: dict[str, Any] = {
    "task_id": "eval_dh_himalaya_broker_alerts",
    "domain": "himalaya_email",
    "harness": "hermes",
    "split": "eval",
    "effort": 75,
    "title": "Triage mock brokerage margin & fill alerts via himalaya CLI",
    "problem": (
        "Use `himalaya` CLI to inspect `INBOX`: flag HIGH severity alerts (`Flagged`), move INFO alerts to `Archive`, "
        "and write `alert_summary.json` with `high_ids` (sorted strings) and `archived_ids` (sorted strings)."
    ),
    "mock_mailboxes": {
        "folders": {
            "INBOX": [
                {"id": "301", "flags": [], "subject": "[HIGH] Margin Cushion Below 15%", "from_name": "Risk", "from": "risk@broker.test", "date": "2025-10-01 09:00:00", "body": "Severity: HIGH. Margin cushion at 12.4%."},
                {"id": "302", "flags": [], "subject": "[INFO] Monthly Statement Ready", "from_name": "Statements", "from": "docs@broker.test", "date": "2025-10-01 09:05:00", "body": "Severity: INFO. PDF ready."},
                {"id": "303", "flags": [], "subject": "[HIGH] API Key Rate Limit Warning", "from_name": "Exchange Ops", "from": "ops@exchange.test", "date": "2025-10-01 09:10:00", "body": "Severity: HIGH. 92% of burst quota used."},
            ],
            "Archive": [],
        },
        "drafts": [],
    },
    "files": {"README.md": "Use `himalaya` CLI.\n"},
    "verify_py": """import json
from pathlib import Path
import os
db = json.loads(Path(os.environ["MOCK_MAIL_DB"]).read_text(encoding="utf-8"))
inbox = {m["id"]: m for m in db["folders"]["INBOX"]}
arch = {m["id"]: m for m in db["folders"]["Archive"]}
assert "Flagged" in inbox["301"]["flags"] and "Flagged" in inbox["303"]["flags"]
assert "302" in arch and "302" not in inbox
s = json.loads(Path("alert_summary.json").read_text(encoding="utf-8"))
assert sorted(str(x) for x in s["high_ids"]) == ["301", "303"]
assert sorted(str(x) for x in s["archived_ids"]) == ["302"]
""",
    "gold_apply": [
        {"op": "bash", "cmd": "himalaya flag add 301 Flagged && himalaya flag add 303 Flagged && himalaya message move Archive 302"},
        {"op": "write", "path": "alert_summary.json", "content": '{"high_ids": ["301", "303"], "archived_ids": ["302"]}\n'},
    ],
}

TRAIN_TASKS_PART1: list[dict[str, Any]] = [
    _QUANT_IBKR_FLEX,
    _QUANT_KRAKEN_OB,
    _QUANT_SHARPE_DRAWDOWN,
    _QUANT_PERP_FUNDING,
    _QUANT_REBALANCE,
    _TAX_FIFO_HIFO,
    _TAX_WASH_SALE,
    _TAX_FX_DIVIDEND,
    _TAX_SQLITE_RECONCILE,
    _TAX_CRYPTO_STAKING,
    _LEGAL_CONFLICT_AUDIT,
    _LEGAL_CAP_TABLE_WATERFALL,
    _LEGAL_NDA_SCANNER,
    _HIMALAYA_INVOICE_TRIAGE,
    _HIMALAYA_SCRIPT_BUGFIX,
    _HIMALAYA_DEADLINE_DIGEST,
]

EVAL_TASKS_PART1: list[dict[str, Any]] = [
    _EVAL_QUANT_OHLCV,
    _EVAL_TAX_SPECID,
    _EVAL_LEGAL_AUDIT,
    _EVAL_HIMALAYA_ALERTS,
]
