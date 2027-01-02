"""Dữ liệu thị trường dạng ma trận và các phép tính khớp lệnh."""
import numpy as np
import pandas as pd

from .costs import trade_costs


def liquidity(prices, window):
    """ADV (USD) và sigma ngày tại mỗi dòng, chỉ dùng `window` dòng tính đến dòng đó."""
    p = prices.sort_values(["symbol", "date"])
    dollar = p["close"] * p["volume"]
    adv = dollar.groupby(p["symbol"]).transform(lambda s: s.rolling(window, min_periods=1).mean())
    ret = p.groupby("symbol")["adj_close"].pct_change()
    sigma = ret.groupby(p["symbol"]).transform(lambda s: s.rolling(window, min_periods=2).std())
    return p[["date", "symbol"]].assign(adv=adv, sigma=sigma)


class Market:
    """Ma trận [ngày, mã] trên lịch = mọi ngày có trong `prices`."""

    def __init__(self, prices, symbols, adv_window):
        self.dates = pd.DatetimeIndex(np.sort(prices["date"].unique()))
        p = prices[prices["symbol"].isin(symbols)]
        self.col = {s: j for j, s in enumerate(sorted(p["symbol"].unique()))}

        def matrix(frame, column):
            wide = frame.pivot(index="date", columns="symbol", values=column)
            return wide.reindex(index=self.dates, columns=list(self.col))

        open_, close, adj = (matrix(p, c).astype(float) for c in ("open", "close", "adj_close"))
        ok = (open_ > 0) & (close > 0) & (adj > 0)
        self.exec_price = (open_ * adj / close).where(ok).to_numpy()  # tổng lợi nhuận
        self.raw_open = open_.where(ok).to_numpy()
        has_row = ((adj > 0) & (close > 0)).to_numpy()
        self.mark = adj.where(adj > 0).ffill().to_numpy()
        self.mark_close = close.where(close > 0).ffill().to_numpy()
        index = np.arange(len(self.dates))[:, None]
        self.last_row = np.maximum.accumulate(np.where(has_row, index, -1), axis=0)

        liq = liquidity(p, adv_window)
        self.adv = matrix(liq, "adv").ffill().to_numpy()
        self.sigma = matrix(liq, "sigma").ffill().to_numpy()

    def can_trade(self, i, symbol):
        j = self.col.get(symbol)
        return j is not None and np.isfinite(self.exec_price[i, j])


def scale_to_cash(section, orders, cash):
    """Hệ số k <= 1 lớn nhất sao cho tổng (k * notional + chi phí) của các lệnh mua không vượt tiền.

    orders: list (notional, raw_price, adv, sigma).
    """
    def need(k):
        return sum(k * n + sum(trade_costs(section, "buy", k * n, k * n / raw, adv, sigma).values())
                   for n, raw, adv, sigma in orders)

    if need(1.0) <= cash + 1e-9:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (mid, high) if need(mid) <= cash else (low, mid)
    return low
