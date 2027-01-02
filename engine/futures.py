"""Backtest futures USDT-M, ký quỹ cô lập từng vị thế (PLAN mục 10).

weights: tỷ trọng có dấu trên vốn, tổng |w| <= 1, tổng short <= max_short_gross. Danh nghĩa = w * đòn bẩy * vốn,
ký quỹ = |w| * vốn. Thứ tự trong ngày d: funding 00:00 -> thanh lý ở open nếu đã gap qua mức -> cân lại ở open
-> funding còn lại -> thanh lý theo low (long) / high (short) -> đóng mã hết giá -> định giá theo close.
Funding tính trên giá open của ngày (không có giá tại đúng giờ funding).
"""
import numpy as np
import pandas as pd

from .costs import COMPONENTS, trade_costs
from .execution import Market
from .types import CASH, COST_COLUMNS, EQUITY_COLUMNS, POSITION_COLUMNS, TRADE_COLUMNS, BacktestResult

MIN_NOTIONAL = 0.01
DELIST_AFTER = 5
FILLED_TOLERANCE = 0.01


def liquidation_price(qty, entry, margin, mmr):
    """Giá mà tại đó ký quỹ + lãi lỗ chạm mức duy trì mmr * |qty| * giá."""
    q = abs(qty)
    return (q * entry - margin) / (q * (1 - mmr)) if qty > 0 else (margin + q * entry) / (q * (1 + mmr))


def _targets(weights, max_short):
    if weights.duplicated(["signal_date", "symbol"]).any():
        raise ValueError("weights trùng (signal_date, symbol)")
    if weights["weight"].isna().any():
        raise ValueError("weight NaN")
    for _, g in weights.groupby("signal_date"):
        if g["weight"].abs().sum() > 1 + 1e-9:
            raise ValueError("tổng |weight| vượt 1 (đòn bẩy đặt bằng tham số leverage)")
        if -g["weight"].clip(upper=0).sum() > max_short + 1e-9:
            raise ValueError(f"tổng short vượt {max_short}")
    return {pd.Timestamp(d): {s: float(v) for s, v in zip(g["symbol"], g["weight"]) if s != CASH and v != 0}
            for d, g in weights.groupby("signal_date")}


def run_futures(weights, prices, costs, funding, initial_capital=10000, leverage=1, delist_after=DELIST_AFTER):
    from .backtest import _frame
    section = costs["crypto_futures"]
    mmr, liq_fee = section["maintenance_margin"], section["liquidation_fee_bps"] / 1e4
    part = costs["max_adv_participation"]
    targets = _targets(weights, section["max_short_gross"])
    symbols = set().union(*targets.values()) if targets else set()
    mkt = Market(prices, symbols, costs["adv_window_days"])
    dates, names = mkt.dates, list(mkt.col)

    def matrix(frame, column, **kw):
        return frame.pivot_table(index="date", columns="symbol", values=column, **kw).reindex(
            index=dates, columns=names).to_numpy(dtype=float)

    picked = prices[prices["symbol"].isin(names)]
    high, low = matrix(picked, "high"), matrix(picked, "low")
    f = funding[funding["symbol"].isin(names)]
    midnight = f["time"] == f["date"]
    rate_open, rate_rest = (np.nan_to_num(matrix(f[mask], "funding_rate", aggfunc="sum")) if mask.any()
                            else np.zeros((len(dates), len(names))) for mask in (midnight, ~midnight))

    signals = sorted(targets)
    start = max(dates.searchsorted(signals[0], side="right") - 1, 0) if signals else len(dates)
    cash, held = float(initial_capital), {}  # mã -> [qty, giá vào, ký quỹ]
    equity, next_signal, current = float(initial_capital), 0, pd.NaT
    equity_rows, trade_rows, cost_rows, position_rows = [], [], [], []

    def record(day, symbol, qty_delta, price, parts, status, fund=0.0):
        total = sum(parts.values())
        trade_rows.append((current, day, symbol, "buy" if qty_delta > 0 else "sell", abs(qty_delta), price,
                           abs(qty_delta) * price, total, status))
        cost_rows.append((day, symbol, *(parts[c] for c in COMPONENTS), fund))

    def pay_funding(day, i, rates):
        for symbol in sorted(held):
            j = mkt.col[symbol]
            price = mkt.exec_price[i, j] if np.isfinite(mkt.exec_price[i, j]) else mkt.mark[i, j]
            amount = held[symbol][0] * price * rates[i, j]
            if amount:
                held[symbol][2] -= amount
                cost_rows.append((day, symbol, 0.0, 0.0, 0.0, 0.0, amount))

    def liquidate(day, symbol, at_open=None):
        nonlocal cash
        qty, entry, margin = held.pop(symbol)
        price = liquidation_price(qty, entry, margin, mmr) if at_open is None else at_open
        remaining = margin + qty * (price - entry)
        if remaining < 0:  # ký quỹ cô lập: lỗ tối đa bằng ký quỹ, ghi ở giá phá sản
            price, remaining = entry - margin / qty, 0.0
        fee = min(abs(qty) * price * liq_fee, max(remaining, 0.0))
        cash += remaining - fee
        record(day, symbol, -qty, price, {"commission": fee, "tax": 0.0, "spread": 0.0, "impact": 0.0},
               "liquidated")

    def breached(symbol, price):
        qty, entry, margin = held[symbol]
        return margin + qty * (price - entry) <= mmr * abs(qty) * price

    def rebalance(day, i, target):
        nonlocal cash
        plan, available = [], cash
        for symbol in sorted(set(target) | set(held)):
            weight = target.get(symbol, 0.0)
            if not mkt.can_trade(i, symbol):
                trade_rows.append((current, day, symbol, "buy" if weight > 0 else "sell", 0.0, np.nan, 0.0, 0.0,
                                   "rejected"))
                continue
            j = mkt.col[symbol]
            price = mkt.exec_price[i, j]
            qty, entry, margin = held.get(symbol, (0.0, price, 0.0))
            released = margin + qty * (price - entry)
            available += released
            wanted = weight * leverage * equity / price
            adv = float(np.nan_to_num(mkt.adv[i - 1, j]))
            sigma = float(np.nan_to_num(mkt.sigma[i - 1, j]))
            plan.append((symbol, price, qty, wanted, adv, sigma))

        def new_qty(row, k):
            symbol, price, qty, wanted, adv, _ = row
            delta = wanted * k - qty
            cap = part * adv / price
            return qty + float(np.clip(delta, -cap, cap))

        def cost_of(row, q):
            _, price, qty, _, adv, sigma = row
            notional = abs(q - qty) * price
            side = "buy" if q > qty else "sell"
            return trade_costs(section, side, notional, abs(q - qty), adv, sigma)

        def need(k):
            total = 0.0
            for row in plan:
                q = new_qty(row, k)
                total += abs(q) * row[1] / leverage + sum(cost_of(row, q).values())
            return total

        k = 1.0
        if need(1.0) > available + 1e-9:
            low_k, high_k = 0.0, 1.0
            for _ in range(50):
                mid = (low_k + high_k) / 2
                low_k, high_k = (mid, high_k) if need(mid) <= available else (low_k, mid)
            k = low_k
        cash = available
        for row in plan:
            symbol, price, qty, wanted, _, _ = row
            q = new_qty(row, k)
            if abs(q - qty) * price >= MIN_NOTIONAL:
                parts = cost_of(row, q)
                cash -= sum(parts.values())
                done = abs(wanted - q) <= FILLED_TOLERANCE * max(abs(wanted), abs(wanted - qty))
                record(day, symbol, q - qty, price, parts, "filled" if done else "partial")
            else:
                q = qty
            if abs(q) * price < MIN_NOTIONAL:
                held.pop(symbol, None)
            else:
                held[symbol] = [q, price, abs(q) * price / leverage]
                cash -= held[symbol][2]

    for i in range(start, len(dates)):
        day = dates[i]
        signal = None
        while next_signal < len(signals) and signals[next_signal] < day:
            signal = signals[next_signal]
            next_signal += 1
        pay_funding(day, i, rate_open)
        for symbol in sorted(held):
            price = mkt.exec_price[i, mkt.col[symbol]]
            if np.isfinite(price) and breached(symbol, price):
                liquidate(day, symbol, at_open=price)
        if signal is not None:
            current = signal
            if i > 0:
                rebalance(day, i, targets[signal])
        pay_funding(day, i, rate_rest)
        for symbol in sorted(held):
            j = mkt.col[symbol]
            adverse = low[i, j] if held[symbol][0] > 0 else high[i, j]
            if np.isfinite(adverse) and breached(symbol, adverse):
                liquidate(day, symbol)
        for symbol in sorted(held):
            j = mkt.col[symbol]
            if i - mkt.last_row[i, j] >= delist_after:
                qty, entry, margin = held.pop(symbol)
                price = mkt.mark[i, j]
                parts = trade_costs(section, "sell" if qty > 0 else "buy", abs(qty) * price, abs(qty))
                cash += margin + qty * (price - entry) - sum(parts.values())
                record(day, symbol, -qty, price, parts, "filled")

        open_value = sum(m + q * (mkt.mark[i, mkt.col[s]] - e) for s, (q, e, m) in held.items())
        previous, equity = equity, cash + open_value
        values = {s: held[s][0] * mkt.mark[i, mkt.col[s]] for s in sorted(held)}
        wallet = cash + sum(m for _, _, m in held.values())
        equity_rows.append((day, equity, wallet, equity / previous - 1 if previous else 0.0,
                            sum(map(abs, values.values())) / equity if equity else 0.0))
        for symbol, value in values.items():
            position_rows.append((day, symbol, held[symbol][0], mkt.mark[i, mkt.col[symbol]], value,
                                  value / equity))

    return BacktestResult(equity=_frame(equity_rows, EQUITY_COLUMNS), trades=_frame(trade_rows, TRADE_COLUMNS),
                          costs=_frame(cost_rows, COST_COLUMNS),
                          positions=_frame(position_rows, POSITION_COLUMNS))


def perp_stats(perp_prices, funding, spot_prices, mapping):
    """Stock perpetual: chỉ đo funding và độ lệch giá close so với cổ phiếu cơ sở. mapping: {mã perp: mã cổ phiếu}."""
    rows = []
    for perp, stock in mapping.items():
        a = perp_prices[perp_prices["symbol"] == perp].set_index("date")["close"]
        b = spot_prices[spot_prices["symbol"] == stock].set_index("date")["close"]
        both = pd.concat([a, b], axis=1, join="inner").dropna()
        rates = funding.loc[funding["symbol"] == perp, "funding_rate"]
        if both.empty or rates.empty:
            continue
        gap = both.iloc[:, 0] / both.iloc[:, 1] - 1
        days = funding.loc[funding["symbol"] == perp, "date"].nunique()
        rows.append((perp, stock, len(both), rates.sum() / days * 365, gap.mean(), gap.abs().mean(),
                     gap.abs().max()))
    return pd.DataFrame(rows, columns=["perp", "stock", "days", "funding_per_year", "mean_gap", "mean_abs_gap",
                                       "max_abs_gap"])
