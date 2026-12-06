#!/usr/bin/env python3
"""100% MIT-licensed Quantitative Finance & Trading Procedural Generator (v3).

Generates fresh, parametrically varied quantitative finance, market microstructure,
and backtest engineering tasks paired with deterministic Python execution verifiers
and gold reference solutions.

Domains (100% original procedural Python, MIT license):
  1. lob_engine       : Price-time Limit Order Book matching engine (GTC/IOC/FOK/Post-Only,
                        cancel-replace priority semantics, maker/taker bps fees, VWAP).
  2. backtest_audit   : Multi-bug backtest & strategy audit (lookahead leak, fill-price lag,
                        annualized Sharpe/ddof error, stop-loss intrabar bug, commission leak).
  3. derivatives_risk : American/European CRR binomial pricer + Greeks, Black-Scholes IV solver
                        + put-call parity arbitrage scanner, or Historical VaR/CVaR + Kelly sizing.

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


def run_verifier_script(code: str, harness: str, timeout: float = 12.0) -> tuple[bool, str]:
    """Run candidate Python code + deterministic test harness in an isolated subprocess."""
    with tempfile.TemporaryDirectory(prefix="v3_fin_") as td:
        sol_p = Path(td) / "solution.py"
        tst_p = Path(td) / "test_harness.py"
        sol_p.write_text(code, encoding="utf-8")
        tst_p.write_text(harness, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(tst_p)],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, f"timeout>{timeout}s"
        if proc.returncode == 0:
            return True, proc.stdout.strip()[-200:] or "PASS"
        err = (proc.stderr or proc.stdout or "").strip()
        return False, err[-400:]


# ---------------------------------------------------------------------------
# Family 1: Limit Order Book (LOB) Matching Engine
# ---------------------------------------------------------------------------

def gen_lob_task(rng: random.Random, idx: int) -> dict[str, Any]:
    maker_bps = rng.choice([-1.0, 0.0, 1.5, 2.0])
    taker_bps = rng.choice([4.0, 5.0, 7.5, 10.0])
    tick_size = rng.choice([1, 5, 10])  # integer ticks for exact arithmetic

    # Build deterministic sequence of events
    events: list[dict[str, Any]] = []
    oid = 1
    base_px = 1000 * tick_size
    active_ids: list[int] = []
    for step in range(28):
        if active_ids and rng.random() < 0.22:
            cid = rng.choice(active_ids)
            if rng.random() < 0.55:
                events.append({"op": "cancel", "id": cid})
                active_ids.remove(cid)
            else:
                new_qty = rng.randint(1, 12)
                events.append({"op": "modify_qty", "id": cid, "new_qty": new_qty})
            continue
        side = rng.choice(["B", "S"])
        offset = rng.randint(-3, 3) * tick_size
        px = base_px + offset
        qty = rng.randint(2, 15)
        tif = rng.choices(["GTC", "IOC", "FOK", "POST_ONLY"], weights=[55, 18, 15, 12])[0]
        events.append({"op": "new", "id": oid, "side": side, "px": px, "qty": qty, "tif": tif})
        if tif in ("GTC", "POST_ONLY"):
            active_ids.append(oid)
        oid += 1

    gold_code = textwrap.dedent(f"""\
        from collections import deque

        class OrderBook:
            def __init__(self, maker_bps: float = {maker_bps}, taker_bps: float = {taker_bps}):
                self.maker_bps = float(maker_bps)
                self.taker_bps = float(taker_bps)
                self.bids = {{}}  # px -> deque of order dicts
                self.asks = {{}}  # px -> deque of order dicts
                self.index = {{}}  # id -> order dict
                self.trades = []

            def _best_opposite(self, side: str):
                book = self.asks if side == "B" else self.bids
                if not book:
                    return None
                return min(book.keys()) if side == "B" else max(book.keys())

            def _crosses(self, side: str, px: int, best_opp) -> bool:
                if best_opp is None:
                    return False
                return px >= best_opp if side == "B" else px <= best_opp

            def _fillable_qty(self, side: str, px: int) -> int:
                book = self.asks if side == "B" else self.bids
                total = 0
                for bpx, q in book.items():
                    if (side == "B" and bpx <= px) or (side == "S" and bpx >= px):
                        total += sum(o["qty"] for o in q)
                return total

            def _remove_from_book(self, order: dict) -> None:
                book = self.bids if order["side"] == "B" else self.asks
                q = book.get(order["px"])
                if q is not None:
                    try:
                        q.remove(order)
                    except ValueError:
                        pass
                    if not q:
                        del book[order["px"]]
                self.index.pop(order["id"], None)

            def process(self, ev: dict) -> dict:
                op = ev["op"]
                if op == "cancel":
                    o = self.index.get(ev["id"])
                    if o is None:
                        return {{"status": "IGNORED", "fills": []}}
                    self._remove_from_book(o)
                    return {{"status": "CANCELED", "fills": []}}

                if op == "modify_qty":
                    o = self.index.get(ev["id"])
                    if o is None:
                        return {{"status": "IGNORED", "fills": []}}
                    new_qty = int(ev["new_qty"])
                    if new_qty <= 0:
                        self._remove_from_book(o)
                        return {{"status": "CANCELED", "fills": []}}
                    if new_qty <= o["qty"]:
                        # Decreasing or equal quantity preserves time priority
                        o["qty"] = new_qty
                        return {{"status": "MODIFIED", "fills": []}}
                    # Increasing quantity loses time priority (moves to back of price level)
                    book = self.bids if o["side"] == "B" else self.asks
                    q = book[o["px"]]
                    q.remove(o)
                    o["qty"] = new_qty
                    q.append(o)
                    return {{"status": "MODIFIED", "fills": []}}

                # op == "new"
                oid = int(ev["id"])
                side = ev["side"]
                px = int(ev["px"])
                qty = int(ev["qty"])
                tif = ev["tif"]

                best_opp = self._best_opposite(side)
                if tif == "POST_ONLY" and self._crosses(side, px, best_opp):
                    return {{"status": "REJECTED", "fills": []}}
                if tif == "FOK" and self._fillable_qty(side, px) < qty:
                    return {{"status": "KILLED", "fills": []}}

                fills = []
                rem = qty
                opp_book = self.asks if side == "B" else self.bids
                while rem > 0:
                    best_opp = self._best_opposite(side)
                    if not self._crosses(side, px, best_opp):
                        break
                    level = opp_book[best_opp]
                    while rem > 0 and level:
                        resting = level[0]
                        fill_qty = min(rem, resting["qty"])
                        notional = fill_qty * best_opp
                        maker_fee = round(notional * self.maker_bps / 10000.0, 6)
                        taker_fee = round(notional * self.taker_bps / 10000.0, 6)
                        trade = {{
                            "taker_id": oid,
                            "maker_id": resting["id"],
                            "px": best_opp,
                            "qty": fill_qty,
                            "maker_fee": maker_fee,
                            "taker_fee": taker_fee,
                        }}
                        fills.append(trade)
                        self.trades.append(trade)
                        rem -= fill_qty
                        resting["qty"] -= fill_qty
                        if resting["qty"] == 0:
                            level.popleft()
                            self.index.pop(resting["id"], None)
                    if not level:
                        del opp_book[best_opp]

                if rem > 0 and tif in ("GTC", "POST_ONLY"):
                    own_book = self.bids if side == "B" else self.asks
                    order = {{"id": oid, "side": side, "px": px, "qty": rem}}
                    own_book.setdefault(px, deque()).append(order)
                    self.index[oid] = order
                    status = "PARTIAL_RESTING" if fills else "RESTING"
                elif rem == 0:
                    status = "FILLED"
                else:
                    status = "PARTIAL_CANCELED" if fills else "CANCELED"
                return {{"status": status, "fills": fills}}

            def summary(self) -> dict:
                total_vol = sum(t["qty"] for t in self.trades)
                total_notional = sum(t["px"] * t["qty"] for t in self.trades)
                vwap = round(total_notional / total_vol, 6) if total_vol else 0.0
                return {{
                    "trade_count": len(self.trades),
                    "total_vol": total_vol,
                    "vwap": vwap,
                    "total_maker_fee": round(sum(t["maker_fee"] for t in self.trades), 6),
                    "total_taker_fee": round(sum(t["taker_fee"] for t in self.trades), 6),
                    "bids": [(px, [o["id"] for o in self.bids[px]], sum(o["qty"] for o in self.bids[px])) for px in sorted(self.bids, reverse=True)],
                    "asks": [(px, [o["id"] for o in self.asks[px]], sum(o["qty"] for o in self.asks[px])) for px in sorted(self.asks)],
                }}
    """)

    # Execute gold to compute exact expected outputs
    ns: dict[str, Any] = {}
    exec(gold_code, ns)
    ob = ns["OrderBook"]()
    expected_res = [ob.process(ev) for ev in events]
    expected_summary = ob.summary()

    prompt = textwrap.dedent(f"""\
        Implement a deterministic price-time priority Limit Order Book class `OrderBook` in Python
        with `maker_bps={maker_bps}` and `taker_bps={taker_bps}` (default arguments on `__init__`).

        Required methods:
        1. `process(self, ev: dict) -> dict` returning `{{"status": str, "fills": list[dict]}}`:
           - `ev["op"] == "new"`: fields `id` (int), `side` ("B" or "S"), `px` (int), `qty` (int), `tif` in `{{"GTC", "IOC", "FOK", "POST_ONLY"}}`.
             * Match against best opposite price levels in strict price-time (FIFO) order.
             * `POST_ONLY`: if the order would immediately cross the opposite book, do NOT match and do NOT rest; return `status="REJECTED"`, `fills=[]`.
             * `FOK`: if total opposite-side liquidity at or better than `px` is strictly less than `qty`, do NOT match anything; return `status="KILLED"`, `fills=[]`.
             * For each fill at resting price `best_opp` and quantity `fill_qty`:
               `notional = fill_qty * best_opp`
               `maker_fee = round(notional * self.maker_bps / 10000.0, 6)`
               `taker_fee = round(notional * self.taker_bps / 10000.0, 6)`
               Append trade dict `{{"taker_id": oid, "maker_id": resting_id, "px": best_opp, "qty": fill_qty, "maker_fee": maker_fee, "taker_fee": taker_fee}}`.
             * Remaining unfilled qty: rests on own book only for `GTC` and `POST_ONLY`.
             * Status codes: `"FILLED"` (rem==0), `"PARTIAL_RESTING"` (fills and rem>0 resting), `"RESTING"` (no fills and resting), `"PARTIAL_CANCELED"` (IOC partial), `"CANCELED"` (IOC zero fills).
           - `ev["op"] == "cancel"`: remove resting order `ev["id"]`; return `"CANCELED"` if present else `"IGNORED"`.
           - `ev["op"] == "modify_qty"`: update resting order `ev["id"]` to `ev["new_qty"]`:
             * If not resting -> `"IGNORED"`.
             * If `new_qty <= 0` -> cancel and return `"CANCELED"`.
             * If `new_qty <= current_qty` -> update in place **preserving FIFO time priority**, return `"MODIFIED"`.
             * If `new_qty > current_qty` -> update qty and **move order to back of its price level queue** (loses time priority), return `"MODIFIED"`.
        2. `summary(self) -> dict` returning:
           - `trade_count`, `total_vol`, `vwap` (`round(total_notional / total_vol, 6)` or `0.0` if no trades),
           - `total_maker_fee`, `total_taker_fee` (each rounded to 6 decimals),
           - `bids`: list of `(px, [order_ids_in_fifo_order], level_total_qty)` sorted by `px` descending,
           - `asks`: list of `(px, [order_ids_in_fifo_order], level_total_qty)` sorted by `px` ascending.

        Return a single self-contained Python code block defining `OrderBook`.
    """)

    harness = textwrap.dedent(f"""\
        import json
        from solution import OrderBook

        events = json.loads({repr(json.dumps(events))})
        expected_res = json.loads({repr(json.dumps(expected_res))})
        expected_summary = json.loads({repr(json.dumps(expected_summary))})

        ob = OrderBook({maker_bps}, {taker_bps})
        got_res = [ob.process(ev) for ev in events]
        assert got_res == expected_res, f"Event mismatch:\\ngot={{got_res[:3]}}\\nexp={{expected_res[:3]}}"
        got_sum = json.loads(json.dumps(ob.summary()))
        assert got_sum == expected_summary, f"Summary mismatch:\\ngot={{got_sum}}\\nexp={{expected_summary}}"

        # Explicit priority-loss check on qty increase vs priority-keep on qty decrease
        ob2 = OrderBook({maker_bps}, {taker_bps})
        ob2.process({{"op": "new", "id": 101, "side": "B", "px": 1000, "qty": 10, "tif": "GTC"}})
        ob2.process({{"op": "new", "id": 102, "side": "B", "px": 1000, "qty": 10, "tif": "GTC"}})
        ob2.process({{"op": "modify_qty", "id": 101, "new_qty": 6}})  # keep priority
        assert json.loads(json.dumps(ob2.summary()["bids"])) == [[1000, [101, 102], 16]], "qty decrease lost priority"
        ob2.process({{"op": "modify_qty", "id": 101, "new_qty": 9}})  # lose priority
        assert json.loads(json.dumps(ob2.summary()["bids"])) == [[1000, [102, 101], 19]], "qty increase did not lose priority"
        print("PASS")
    """)

    return {
        "id": f"v3_fin_lob_{idx:04d}",
        "domain": "finance_trading",
        "family": "lob_engine",
        "prompt": prompt,
        "gold_code": gold_code,
        "buggy_code": "class OrderBook:\n    def __init__(self, *a, **k): pass\n    def process(self, ev): return {'status': 'IGNORED', 'fills': []}\n    def summary(self): return {}\n",
        "harness": harness,
        "license": "MIT",
        "meta": {"maker_bps": maker_bps, "taker_bps": taker_bps, "tick_size": tick_size},
    }


# ---------------------------------------------------------------------------
# Family 2: Quantitative Backtest Bug Audit (Compound Subtle Leaks)
# ---------------------------------------------------------------------------

def gen_backtest_audit_task(rng: random.Random, idx: int) -> dict[str, Any]:
    fast_w = rng.choice([3, 4, 5])
    slow_w = rng.choice([8, 10, 12])
    fee_bps = rng.choice([5.0, 10.0, 15.0])
    rf_annual = rng.choice([0.0, 0.02, 0.04])
    stop_pct = rng.choice([0.03, 0.05, 0.07])

    gold_code = textwrap.dedent(f"""\
        import math

        def run_backtest(
            opens: list[float],
            highs: list[float],
            lows: list[float],
            closes: list[float],
            initial_cash: float = 100_000.0,
            fast_w: int = {fast_w},
            slow_w: int = {slow_w},
            fee_bps: float = {fee_bps},
            stop_pct: float = {stop_pct},
            rf_annual: float = {rf_annual},
        ) -> dict:
            n = len(closes)
            assert len(opens) == len(highs) == len(lows) == n and n > slow_w
            cash = float(initial_cash)
            shares = 0.0
            entry_px = 0.0
            pending_signal = 0  # +1 buy at next open, -1 sell at next open
            trades = 0
            equity_curve = []

            for t in range(n):
                # 1. Execute signal generated from bar t-1 close at bar t OPEN (no lookahead!)
                if pending_signal == 1 and shares == 0.0:
                    fill_px = opens[t]
                    # Reserve cash for commission: qty * fill_px * (1 + fee_rate) = cash
                    fee_rate = fee_bps / 10000.0
                    shares = cash / (fill_px * (1.0 + fee_rate))
                    cost = shares * fill_px
                    fee = cost * fee_rate
                    cash -= (cost + fee)
                    entry_px = fill_px
                    trades += 1
                elif pending_signal == -1 and shares > 0.0:
                    fill_px = opens[t]
                    fee_rate = fee_bps / 10000.0
                    proceeds = shares * fill_px
                    fee = proceeds * fee_rate
                    cash += (proceeds - fee)
                    shares = 0.0
                    entry_px = 0.0
                    trades += 1
                pending_signal = 0

                # 2. Intrabar stop-loss check (triggers if low[t] <= stop_price; fills at min(open[t], stop_price))
                if shares > 0.0:
                    stop_px = entry_px * (1.0 - stop_pct)
                    if lows[t] <= stop_px:
                        fill_px = min(opens[t], stop_px)
                        fee_rate = fee_bps / 10000.0
                        proceeds = shares * fill_px
                        fee = proceeds * fee_rate
                        cash += (proceeds - fee)
                        shares = 0.0
                        entry_px = 0.0
                        trades += 1

                # 3. Mark-to-market at bar t close
                equity = cash + shares * closes[t]
                equity_curve.append(equity)

                # 4. Generate signal AFTER close[t] using strictly closes[:t+1] (for execution at bar t+1 open)
                if t >= slow_w - 1:
                    fast_ma = sum(closes[t - fast_w + 1 : t + 1]) / fast_w
                    slow_ma = sum(closes[t - slow_w + 1 : t + 1]) / slow_w
                    if fast_ma > slow_ma and shares == 0.0:
                        pending_signal = 1
                    elif fast_ma < slow_ma and shares > 0.0:
                        pending_signal = -1

            # Daily simple returns from equity_curve
            rets = [(equity_curve[i] / equity_curve[i - 1]) - 1.0 for i in range(1, n)]
            rf_daily = rf_annual / 252.0
            excess = [r - rf_daily for r in rets]
            mean_ex = sum(excess) / len(excess)
            var_ex = sum((x - mean_ex) ** 2 for x in excess) / (len(excess) - 1)  # sample std (ddof=1)
            std_ex = math.sqrt(var_ex)
            sharpe = (mean_ex / std_ex) * math.sqrt(252.0) if std_ex > 1e-12 else 0.0

            # Max drawdown (positive fraction in [0, 1])
            peak = equity_curve[0]
            max_dd = 0.0
            for eq in equity_curve:
                if eq > peak:
                    peak = eq
                dd = (peak - eq) / peak if peak > 0 else 0.0
                if dd > max_dd:
                    max_dd = dd

            return {{
                "final_equity": round(equity_curve[-1], 6),
                "total_return": round((equity_curve[-1] / initial_cash) - 1.0, 8),
                "sharpe": round(sharpe, 6),
                "max_drawdown": round(max_dd, 8),
                "trades": trades,
            }}
    """)

    # Inject 4 realistic subtle compound bugs into the starter module!
    buggy_code = textwrap.dedent(f"""\
        import math

        def run_backtest(
            opens: list[float],
            highs: list[float],
            lows: list[float],
            closes: list[float],
            initial_cash: float = 100_000.0,
            fast_w: int = {fast_w},
            slow_w: int = {slow_w},
            fee_bps: float = {fee_bps},
            stop_pct: float = {stop_pct},
            rf_annual: float = {rf_annual},
        ) -> dict:
            n = len(closes)
            cash = float(initial_cash)
            shares = 0.0
            entry_px = 0.0
            trades = 0
            equity_curve = []

            for t in range(n):
                # Compute moving averages and trade immediately on bar t
                if t >= slow_w - 1:
                    fast_ma = sum(closes[t - fast_w + 1 : t + 1]) / fast_w
                    slow_ma = sum(closes[t - slow_w + 1 : t + 1]) / slow_w
                    fee_rate = fee_bps / 10000.0
                    if fast_ma > slow_ma and shares == 0.0:
                        fill_px = opens[t]
                        shares = cash / fill_px
                        cash -= shares * fill_px + shares * fill_px * fee_rate
                        entry_px = fill_px
                        trades += 1
                    elif fast_ma < slow_ma and shares > 0.0:
                        fill_px = opens[t]
                        proceeds = shares * fill_px
                        cash += proceeds - proceeds * fee_rate
                        shares = 0.0
                        entry_px = 0.0
                        trades += 1

                # Stop-loss check
                if shares > 0.0:
                    stop_px = entry_px * (1.0 - stop_pct)
                    if closes[t] <= stop_px:
                        fee_rate = fee_bps / 10000.0
                        proceeds = shares * stop_px
                        cash += proceeds - proceeds * fee_rate
                        shares = 0.0
                        entry_px = 0.0
                        trades += 1

                equity_curve.append(cash + shares * closes[t])

            rets = [(equity_curve[i] / equity_curve[i - 1]) - 1.0 for i in range(1, n)]
            excess = [r - rf_annual for r in rets]
            mean_ex = sum(excess) / len(excess)
            std_ex = math.sqrt(sum((x - mean_ex) ** 2 for x in excess) / len(excess))
            sharpe = (mean_ex / std_ex) * math.sqrt(252.0) if std_ex > 1e-12 else 0.0

            peak = equity_curve[0]
            max_dd = 0.0
            for eq in equity_curve:
                if eq > peak:
                    peak = eq
                max_dd = max(max_dd, (peak - eq) / peak)

            return {{
                "final_equity": round(equity_curve[-1], 6),
                "total_return": round((equity_curve[-1] / initial_cash) - 1.0, 8),
                "sharpe": round(sharpe, 6),
                "max_drawdown": round(max_dd, 8),
                "trades": trades,
            }}
    """)

    # Generate 4 deterministic synthetic OHLC paths for testing
    paths = []
    for p_idx in range(4):
        px = 100.0 + p_idx * 15.0
        opens, highs, lows, closes = [], [], [], []
        for bar in range(65):
            gap = rng.uniform(-0.025, 0.025)
            op = round(px * (1.0 + gap), 4)
            drift = 0.004 * math.sin(bar / 6.0 + p_idx) + rng.uniform(-0.03, 0.03)
            cl = round(max(5.0, op * (1.0 + drift)), 4)
            hi = round(max(op, cl) * (1.0 + rng.uniform(0.002, 0.028)), 4)
            lo = round(min(op, cl) * (1.0 - rng.uniform(0.002, 0.038)), 4)
            opens.append(op); highs.append(hi); lows.append(lo); closes.append(cl)
            px = cl
        paths.append((opens, highs, lows, closes))

    ns: dict[str, Any] = {}
    exec(gold_code, ns)
    expected = [ns["run_backtest"](*p) for p in paths]

    prompt = textwrap.dedent(f"""\
        Audit and repair the buggy Python quantitative backtesting function below.
        It has multiple subtle real-world trading/statistics bugs (lookahead bias, cash/fee sizing,
        intrabar stop-loss detection & gap-down fill semantics, and annualized Sharpe calculation).

        Exact required specification for `run_backtest`:
        1. **No lookahead (T+1 open execution):**
           - Moving-average crossover signals are computed AFTER bar `t` closes using `closes[t-fast_w+1 : t+1]`
             and `closes[t-slow_w+1 : t+1]` (for `t >= slow_w - 1`).
           - If `fast_ma > slow_ma` and currently flat (`shares == 0`), queue a BUY to execute at bar `t+1` OPEN.
           - If `fast_ma < slow_ma` and currently long (`shares > 0`), queue a SELL to execute at bar `t+1` OPEN.
           - Signals queued on bar `t-1` execute at the START of bar `t` at `opens[t]`.
        2. **Cash-constrained commission sizing:**
           - When buying with all available `cash` at `fill_px` with `fee_rate = fee_bps / 10000.0`,
             buy `shares = cash / (fill_px * (1.0 + fee_rate))` so `cash` never goes negative after deducting `shares * fill_px * (1 + fee_rate)`.
           - When selling, add `proceeds * (1.0 - fee_rate)` to `cash`.
        3. **Intrabar stop-loss with gap-down handling:**
           - After open execution on bar `t`, if `shares > 0`, let `stop_px = entry_px * (1.0 - stop_pct)`.
           - Trigger if `lows[t] <= stop_px`, filling at `min(opens[t], stop_px)` (realistic gap-down slippage!).
           - Apply selling fee `fee_rate`, clear position, increment `trades`.
        4. **Mark-to-market & Annualized Sharpe:**
           - Record `equity_curve.append(cash + shares * closes[t])` after intrabar stop check.
           - Daily excess returns: `r_i - (rf_annual / 252.0)` for simple daily returns `equity_curve[i]/equity_curve[i-1] - 1`.
           - Use **sample standard deviation (`ddof=1`)** and annualize by `math.sqrt(252.0)` (`0.0` if `std <= 1e-12`).
           - Return `{{"final_equity": round(..., 6), "total_return": round(..., 8), "sharpe": round(..., 6), "max_drawdown": round(..., 8), "trades": trades}}`.

        Buggy starter code:
        ```python
        {buggy_code.strip()}
        ```

        Return a single self-contained Python code block with the repaired `run_backtest`.
    """)

    harness = textwrap.dedent(f"""\
        import math
        from solution import run_backtest

        paths = {json.dumps(paths)}
        expected = {json.dumps(expected)}
        for i, (p, exp) in enumerate(zip(paths, expected)):
            got = run_backtest(*p)
            assert got["trades"] == exp["trades"], f"path {{i}} trades got={{got['trades']}} exp={{exp['trades']}}"
            for k in ("final_equity", "total_return", "sharpe", "max_drawdown"):
                assert math.isclose(got[k], exp[k], rel_tol=1e-7, abs_tol=1e-6), (
                    f"path {{i}} {{k}}: got={{got[k]}} exp={{exp[k]}}"
                )
        print("PASS")
    """)

    return {
        "id": f"v3_fin_backtest_{idx:04d}",
        "domain": "finance_trading",
        "family": "backtest_audit",
        "prompt": prompt,
        "gold_code": gold_code,
        "buggy_code": buggy_code,
        "harness": harness,
        "license": "MIT",
        "meta": {"fast_w": fast_w, "slow_w": slow_w, "fee_bps": fee_bps, "stop_pct": stop_pct, "rf_annual": rf_annual},
    }


# ---------------------------------------------------------------------------
# Family 3: Derivatives Pricing, Greeks, IV & Risk (CRR Binomial + Parity)
# ---------------------------------------------------------------------------

def gen_derivatives_task(rng: random.Random, idx: int) -> dict[str, Any]:
    steps = rng.choice([40, 60, 80, 100])
    style = rng.choice(["american", "european"])

    gold_code = textwrap.dedent("""\
        import math

        def _norm_cdf(x: float) -> float:
            return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

        def bs_price(spot: float, strike: float, t: float, r: float, q: float, sigma: float, is_call: bool) -> float:
            if t <= 0.0:
                return max(0.0, spot - strike) if is_call else max(0.0, strike - spot)
            sqrt_t = math.sqrt(t)
            d1 = (math.log(spot / strike) + (r - q + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t)
            d2 = d1 - sigma * sqrt_t
            disc_q = math.exp(-q * t)
            disc_r = math.exp(-r * t)
            if is_call:
                return spot * disc_q * _norm_cdf(d1) - strike * disc_r * _norm_cdf(d2)
            return strike * disc_r * _norm_cdf(-d2) - spot * disc_q * _norm_cdf(-d1)

        def implied_vol(
            market_price: float,
            spot: float,
            strike: float,
            t: float,
            r: float,
            q: float,
            is_call: bool,
            tol: float = 1e-9,
        ) -> float:
            lo, hi = 1e-6, 5.0
            for _ in range(120):
                mid = 0.5 * (lo + hi)
                val = bs_price(spot, strike, t, r, q, mid, is_call)
                if abs(val - market_price) < tol or (hi - lo) < tol:
                    return mid
                if val < market_price:
                    lo = mid
                else:
                    hi = mid
            return 0.5 * (lo + hi)

        def crr_option_greeks(
            spot: float,
            strike: float,
            t: float,
            r: float,
            q: float,
            sigma: float,
            steps: int,
            is_call: bool,
            american: bool = True,
        ) -> dict:
            dt = t / steps
            u = math.exp(sigma * math.sqrt(dt))
            d = 1.0 / u
            disc = math.exp(-r * dt)
            p = (math.exp((r - q) * dt) - d) / (u - d)
            assert 0.0 < p < 1.0, "Non-arbitrage condition violated"

            # Terminal payoffs at step N
            vals = []
            for j in range(steps + 1):
                s_T = spot * (u ** j) * (d ** (steps - j))
                payoff = max(0.0, s_T - strike) if is_call else max(0.0, strike - s_T)
                vals.append(payoff)

            level2 = None
            level1 = None
            for i in range(steps - 1, -1, -1):
                nxt = []
                for j in range(i + 1):
                    cont = disc * (p * vals[j + 1] + (1.0 - p) * vals[j])
                    if american:
                        s_ij = spot * (u ** j) * (d ** (i - j))
                        ex = max(0.0, s_ij - strike) if is_call else max(0.0, strike - s_ij)
                        nxt.append(max(cont, ex))
                    else:
                        nxt.append(cont)
                vals = nxt
                if i == 2:
                    level2 = list(vals)
                elif i == 1:
                    level1 = list(vals)

            price = vals[0]
            s_u = spot * u
            s_d = spot * d
            delta = (level1[1] - level1[0]) / (s_u - s_d)

            s_uu = spot * u * u
            s_ud = spot
            s_dd = spot * d * d
            delta_u = (level2[2] - level2[1]) / (s_uu - s_ud)
            delta_d = (level2[1] - level2[0]) / (s_ud - s_dd)
            gamma = (delta_u - delta_d) / (0.5 * (s_uu - s_dd))
            theta = (level2[1] - price) / (2.0 * dt)

            return {
                "price": price,
                "delta": delta,
                "gamma": gamma,
                "theta": theta,
            }
    """)

    test_cases = []
    for _ in range(6):
        s = round(rng.uniform(70.0, 140.0), 2)
        k = round(s * rng.uniform(0.85, 1.15), 2)
        t = round(rng.uniform(0.25, 1.5), 2)
        r = round(rng.uniform(0.01, 0.06), 4)
        q = round(rng.uniform(0.0, 0.04), 4)
        sig = round(rng.uniform(0.15, 0.45), 3)
        is_call = rng.choice([True, False])
        test_cases.append((s, k, t, r, q, sig, steps, is_call, style == "american"))

    ns: dict[str, Any] = {}
    exec(gold_code, ns)
    expected = [ns["crr_option_greeks"](*tc) for tc in test_cases]
    expected_bs = [ns["bs_price"](tc[0], tc[1], tc[2], tc[3], tc[4], tc[5], tc[7]) for tc in test_cases]

    prompt = textwrap.dedent(f"""\
        Implement a pure-Python (stdlib `math` only) derivatives pricing & Greeks module with:
        1. `bs_price(spot, strike, t, r, q, sigma, is_call) -> float`:
           Exact Black-Scholes-Merton price with continuous dividend yield `q`.
        2. `implied_vol(market_price, spot, strike, t, r, q, is_call, tol=1e-9) -> float`:
           Deterministic solver inverting `bs_price` on `[1e-6, 5.0]` to within `tol`.
        3. `crr_option_greeks(spot, strike, t, r, q, sigma, steps, is_call, american=True) -> dict`:
           Cox-Ross-Rubinstein binomial tree (`u = exp(sigma*sqrt(dt))`, `d = 1/u`,
           `p = (exp((r - q)*dt) - d) / (u - d)`, `disc = exp(-r*dt)`).
           Compute tree-embedded Greeks from levels 0, 1, and 2:
           - `delta = (V_1u - V_1d) / (S_u - S_d)`
           - `gamma = ((V_2uu - V_2ud)/(S_uu - S_ud) - (V_2ud - V_2dd)/(S_ud - S_dd)) / (0.5 * (S_uu - S_dd))`
           - `theta = (V_2ud - V_0) / (2 * dt)` (annualized time derivative, negative for standard time decay)
           Return `{{"price": float, "delta": float, "gamma": float, "theta": float}}`.

        Verify internally that Put-Call Parity holds for European options and American >= European.
        Return a single self-contained Python code block.
    """)

    harness = textwrap.dedent(f"""\
        import json, math
        from solution import bs_price, implied_vol, crr_option_greeks

        test_cases = json.loads({repr(json.dumps(test_cases))})
        expected = json.loads({repr(json.dumps(expected))})
        expected_bs = json.loads({repr(json.dumps(expected_bs))})

        for i, (tc, exp, exp_bs) in enumerate(zip(test_cases, expected, expected_bs)):
            s, k, t, r, q, sig, steps, is_call, american = tc
            p_bs = bs_price(s, k, t, r, q, sig, is_call)
            assert math.isclose(p_bs, exp_bs, rel_tol=1e-7, abs_tol=1e-7), f"bs {{i}}: {{p_bs}} vs {{exp_bs}}"
            iv = implied_vol(p_bs, s, k, t, r, q, is_call)
            assert math.isclose(iv, sig, rel_tol=1e-6, abs_tol=1e-6), f"iv {{i}}: {{iv}} vs {{sig}}"
            # Put-call parity check
            c = bs_price(s, k, t, r, q, sig, True)
            p = bs_price(s, k, t, r, q, sig, False)
            rhs = s * math.exp(-q * t) - k * math.exp(-r * t)
            assert math.isclose(c - p, rhs, abs_tol=1e-7), "Put-call parity failed"

            g = crr_option_greeks(*tc)
            for key in ("price", "delta", "gamma", "theta"):
                assert math.isclose(g[key], exp[key], rel_tol=1e-6, abs_tol=1e-6), (
                    f"crr {{i}} {{key}}: got={{g[key]}} exp={{exp[key]}}"
                )
            if american:
                g_eu = crr_option_greeks(s, k, t, r, q, sig, steps, is_call, american=False)
                assert g["price"] + 1e-9 >= g_eu["price"], "American < European"
        print("PASS")
    """)

    return {
        "id": f"v3_fin_deriv_{idx:04d}",
        "domain": "finance_trading",
        "family": "derivatives_risk",
        "prompt": prompt,
        "gold_code": gold_code,
        "buggy_code": "def bs_price(*a,**k): return 0.0\ndef implied_vol(*a,**k): return 0.0\ndef crr_option_greeks(*a,**k): return {'price':0,'delta':0,'gamma':0,'theta':0}\n",
        "harness": harness,
        "license": "MIT",
        "meta": {"steps": steps, "style": style},
    }


def verify_finance_task(task: dict[str, Any], response: str) -> tuple[bool, str]:
    code = extract_python_code(response)
    if not code:
        return False, "no_python_code_block"
    return run_verifier_script(code, task["harness"])


def generate_batch(count: int = 90, seed: int = 20260302) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    gens = [gen_lob_task, gen_backtest_audit_task, gen_derivatives_task]
    return [gens[i % len(gens)](rng, i) for i in range(count)]


def self_test() -> None:
    items = generate_batch(count=9, seed=101)
    for item in items:
        ok, msg = verify_finance_task(item, f"```python\n{item['gold_code']}\n```")
        assert ok, f"Gold failed on {item['id']}: {msg}"
        ok_bad, _ = verify_finance_task(item, f"```python\n{item['buggy_code']}\n```")
        assert not ok_bad, f"Buggy starter unexpectedly passed on {item['id']}"
    print(f"[gen_finance_trading] PASS ({len(items)} tasks verified: gold PASS, buggy FAIL)")


if __name__ == "__main__":
    self_test()
