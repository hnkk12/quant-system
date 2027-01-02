"""Mô phỏng danh mục theo ngày, chỉ long (spot, stocks). Futures: xem futures.py.

Thứ tự trong phiên d: tiền bán đến hạn về -> lập lệnh từ tín hiệu có signal_date < d (chỉ dùng dữ liệu
đến close phiên trước) -> khớp bán rồi mua ở open -> thanh lý mã hết giá -> định giá theo adj_close.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from data.config import data_dir

from .costs import COMPONENTS, trade_costs
from .execution import Market, scale_to_cash
from .futures import run_futures
from .types import (CASH, COST_COLUMNS, EQUITY_COLUMNS, POSITION_COLUMNS, TRADE_COLUMNS, WEIGHT_COLUMNS,
                    BacktestResult)

MIN_NOTIONAL = 0.01  # lệnh nhỏ hơn 1 cent bỏ qua
FILLED_TOLERANCE = 0.01  # lệnh mua hụt tối đa 1% (do chừa phí) vẫn ghi filled, phần hụt bỏ
DELIST_AFTER = 5     # giả định: số phiên liền không có giá thì coi là hết giao dịch (cũng là hạn lệnh chờ)


@dataclass
class Order:
    symbol: str
    side: str
    signal_date: pd.Timestamp
    remaining: float   # mua: USD; bán: số lượng
    cap: float         # trần USD (tỷ lệ ADV)
    adv: float
    sigma: float
    capped: bool = False
    filled_any: bool = False
    age: int = 0       # số phiên không có open


def _check_weights(weights):
    missing = set(WEIGHT_COLUMNS) - set(weights.columns)
    if missing:
        raise ValueError(f"weights thiếu cột {sorted(missing)}")
    w = weights[WEIGHT_COLUMNS]
    if w["weight"].isna().any() or (w["weight"] < 0).any():
        raise ValueError("spot/stocks: weight phải >= 0, không NaN")
    if w.duplicated(["signal_date", "symbol"]).any():
        raise ValueError("weights trùng (signal_date, symbol)")
    if (w.groupby("signal_date")["weight"].sum() > 1 + 1e-9).any():
        raise ValueError("tổng weight vượt 1 (spot không đòn bẩy)")
    return {pd.Timestamp(d): {s: float(v) for s, v in zip(g["symbol"], g["weight"]) if s != CASH and v > 0}
            for d, g in w.groupby("signal_date")}


def run_backtest(weights, prices, costs, initial_capital=10000, market="stocks", funding=None,
                 delist_after=DELIST_AFTER, leverage=1, cash_rate=None):
    """cash_rate: Series lãi mỗi phiên theo ngày, trả trên tiền mặt (kể cả chờ thanh toán). Không áp cho futures."""
    if market == "crypto_futures":
        if funding is None:
            raise ValueError("futures cần bảng funding")
        return run_futures(weights, prices, costs, funding, initial_capital, leverage, delist_after)
    if not costs.get("fractional_shares", True):
        raise NotImplementedError("chỉ hỗ trợ mua lẻ (fractional_shares: true)")
    section = costs[market]
    settle_days = section.get("settlement_days", 0)
    use_unsettled = section.get("buy_with_unsettled", True)
    haircut = costs.get("delist_haircut", 0.0)
    if not 0 <= haircut <= 1:
        raise ValueError("delist_haircut phải trong [0, 1]")
    part = costs["max_adv_participation"]
    targets = _check_weights(weights)
    if prices.duplicated(["date", "symbol"]).any():
        raise ValueError("prices trùng (date, symbol)")

    symbols = set().union(*targets.values()) if targets else set()
    mkt = Market(prices, symbols, costs["adv_window_days"])
    dates = mkt.dates
    signals = sorted(targets)
    start = max(dates.searchsorted(signals[0], side="right") - 1, 0) if signals else len(dates)  # không có tín hiệu: kết quả rỗng

    cash, unsettled, held = float(initial_capital), [], {}  # unsettled: (phiên về, USD)
    orders, next_signal = [], 0
    equity_rows, trade_rows, cost_rows, position_rows = [], [], [], []
    equity, current_signal = float(initial_capital), pd.NaT
    rates = None if cash_rate is None else cash_rate.reindex(dates).fillna(0).to_numpy()

    def reject(order, day):
        trade_rows.append((order.signal_date, day, order.symbol, order.side, 0.0, np.nan, 0.0, 0.0, "rejected"))

    def drop(order, day):
        if not order.filled_any:
            reject(order, day)
        orders.remove(order)

    def fill(order_signal, day, symbol, side, qty, price, notional, parts, status):
        total = sum(parts.values())
        trade_rows.append((order_signal, day, symbol, side, qty, price, notional, total, status))
        cost_rows.append((day, symbol, *(parts[c] for c in COMPONENTS), 0.0))
        return total

    def receive(i, amount):
        nonlocal cash
        if settle_days:
            unsettled.append((i + settle_days, amount))
        else:
            cash += amount

    for i in range(start, len(dates)):
        day = dates[i]
        if rates is not None and i > start:
            cash += (cash + sum(a for _, a in unsettled)) * rates[i]
        cash += sum(a for due, a in unsettled if due <= i)
        unsettled = [(due, a) for due, a in unsettled if due > i]

        signal = None
        while next_signal < len(signals) and signals[next_signal] < day:
            signal = signals[next_signal]
            next_signal += 1
        if signal is not None:
            for order in list(orders):
                drop(order, day)
            current_signal = signal
            target = targets[signal]
            for symbol in sorted(set(target) | set(held)):
                j = mkt.col.get(symbol)
                value = held[symbol] * mkt.mark[i - 1, j] if symbol in held else 0.0
                delta = target.get(symbol, 0.0) * equity - value
                if abs(delta) < MIN_NOTIONAL:
                    continue
                adv = mkt.adv[i - 1, j] if j is not None and i > 0 else np.nan
                sigma = mkt.sigma[i - 1, j] if j is not None and i > 0 else np.nan
                adv = float(adv) if np.isfinite(adv) else 0.0
                order = Order(symbol, "buy" if delta > 0 else "sell", signal, delta, part * adv,
                              adv, float(sigma) if np.isfinite(sigma) else 0.0)
                if delta > 0:
                    order.remaining, order.capped = min(delta, order.cap), delta > order.cap
                else:
                    order.remaining = held[symbol] if symbol not in target else \
                        min(held[symbol], -delta / mkt.mark[i - 1, j])
                if order.remaining <= 0:
                    reject(order, day)
                else:
                    orders.append(order)

        # lệnh chờ không có open: hết hạn sau delist_after phiên
        for order in list(orders):
            if not mkt.can_trade(i, order.symbol):
                order.age += 1
                if order.age >= delist_after:
                    drop(order, day)

        for order in [o for o in orders if o.side == "sell" and mkt.can_trade(i, o.symbol)]:
            j = mkt.col[order.symbol]
            price, raw = mkt.exec_price[i, j], mkt.raw_open[i, j]
            wanted = min(order.remaining, held[order.symbol])
            qty = min(wanted, order.cap / price)
            if qty * price >= MIN_NOTIONAL:
                notional = qty * price
                parts = trade_costs(section, "sell", notional, notional / raw, order.adv, order.sigma)
                status = "partial" if qty < wanted else "filled"
                total = fill(order.signal_date, day, order.symbol, "sell", qty, price, notional, parts, status)
                receive(i, notional - total)
                held[order.symbol] -= qty
                if held[order.symbol] * price < 1e-6:
                    del held[order.symbol]
                order.filled_any = True
            drop(order, day)  # phần vượt trần ADV bị hủy

        buys = [o for o in orders if o.side == "buy" and mkt.can_trade(i, o.symbol)]
        if buys:
            raws = [mkt.raw_open[i, mkt.col[o.symbol]] for o in buys]
            available = cash + (sum(a for _, a in unsettled) if use_unsettled else 0.0)
            k = scale_to_cash(section, [(o.remaining, r, o.adv, o.sigma) for o, r in zip(buys, raws)], available)
            done = k >= 1 - FILLED_TOLERANCE
            waiting = (bool(unsettled) and not use_unsettled) or any(o.side == "sell" for o in orders)
            for order, raw in zip(buys, raws):
                notional = k * order.remaining
                if notional >= MIN_NOTIONAL:
                    price = mkt.exec_price[i, mkt.col[order.symbol]]
                    parts = trade_costs(section, "buy", notional, notional / raw, order.adv, order.sigma)
                    status = "filled" if done and not order.capped else "partial"
                    total = fill(order.signal_date, day, order.symbol, "buy", notional / price, price,
                                 notional, parts, status)
                    cash -= notional + total
                    held[order.symbol] = held.get(order.symbol, 0.0) + notional / price
                    order.filled_any = True
                    order.remaining -= notional
                # thiếu tiền nhưng còn lệnh bán chờ (hoặc tiền chưa về): giữ phần dư cho phiên sau
                if done or not waiting or order.remaining < MIN_NOTIONAL:
                    drop(order, day)

        for symbol in sorted(held):
            j = mkt.col[symbol]
            if i - mkt.last_row[i, j] >= delist_after:
                qty, price = held.pop(symbol), mkt.mark[i, j] * (1 - haircut)
                notional = qty * price
                parts = trade_costs(section, "sell", notional, notional / mkt.mark_close[i, j])
                total = fill(current_signal, day, symbol, "sell", qty, price, notional, parts, "filled")
                receive(i, notional - total)
                for order in [o for o in orders if o.symbol == symbol]:
                    orders.remove(order)

        total_cash = cash + sum(a for _, a in unsettled)
        if total_cash < -1e-6 or (not use_unsettled and cash < -1e-6):
            raise RuntimeError(f"tiền âm {total_cash} ngày {day.date()}")
        values = {s: held[s] * mkt.mark[i, mkt.col[s]] for s in sorted(held)}
        previous, equity = equity, total_cash + sum(values.values())
        equity_rows.append((day, equity, total_cash, equity / previous - 1, sum(values.values()) / equity))
        for symbol, value in values.items():
            position_rows.append((day, symbol, held[symbol], mkt.mark[i, mkt.col[symbol]], value, value / equity))

    return BacktestResult(
        equity=_frame(equity_rows, EQUITY_COLUMNS),
        trades=_frame(trade_rows, TRADE_COLUMNS),
        costs=_frame(cost_rows, COST_COLUMNS),
        positions=_frame(position_rows, POSITION_COLUMNS),
    )


def _frame(rows, columns):
    df = pd.DataFrame(rows, columns=columns)
    for c in columns:
        if c in ("date", "signal_date"):
            df[c] = pd.to_datetime(df[c]).astype("datetime64[ns]")
        elif c in ("symbol", "side", "status"):
            df[c] = df[c].astype("str")
        else:
            df[c] = df[c].astype(float)
    return df


def save_result(result, run_id):
    path = data_dir() / "processed" / "results" / run_id
    path.mkdir(parents=True, exist_ok=True)
    for name in ("equity", "trades", "costs", "positions"):
        getattr(result, name).to_parquet(path / f"{name}.parquet", index=False)
    return path
