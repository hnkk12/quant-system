"""Họ B (xu hướng đa tài sản), C (cân bằng rủi ro), D (crypto theo xu hướng): tỷ trọng tại các ngày tín hiệu.

Mọi giá trị tại ngày t chỉ dùng giá tới close t. Tài sản chưa đủ lịch sử thì không được tính.
"""
import numpy as np
import pandas as pd

from features.price import row_at
from features.universe import crypto_universe
from portfolio.construct import cap_weights
from risk.covariance import covariance

UNIVERSES = {"tat_ca": (), "bo_UUP": ("UUP",), "bo_UUP_SHY": ("UUP", "SHY")}


class Panel:
    """Ma trận giá, lợi suất, chỉ số tiền mặt trên một lịch chung."""

    def __init__(self, prices, rf, periods=252):
        self.prices = prices.sort_index()
        self.periods = periods
        self.returns = self.prices.pct_change(fill_method=None)
        self.rf = rf.reindex(self.prices.index).ffill().fillna(0.0)
        self.cash = (1 + self.rf).cumprod()
        self._cache = {}

    def vol(self, window):
        if window not in self._cache:
            self._cache[window] = self.returns.rolling(window, min_periods=window).std() * np.sqrt(self.periods)
        return self._cache[window]

    def excess(self, date, offset):
        """Lợi suất từng tài sản trừ lãi tiền mặt trong `offset` tính tới date (NaN nếu chưa đủ)."""
        days = self.prices.index
        i, j = row_at(days, date), row_at(days, date - offset)
        if j < 0:
            return pd.Series(np.nan, index=self.prices.columns)
        return self.prices.iloc[i] / self.prices.iloc[j] - self.cash.iloc[i] / self.cash.iloc[j]


def trend_signal(panel, date, lookbacks, unit="months"):
    """Tỷ lệ các độ dài có lợi suất vượt tiền mặt dương; NaN nếu thiếu lịch sử cho độ dài nào đó."""
    parts = pd.concat([panel.excess(date, pd.DateOffset(**{unit: n})) for n in lookbacks], axis=1)
    return (parts > 0).mean(axis=1).where(parts.notna().all(axis=1))


def trend_weights(panel, dates, params):
    """B: mỗi tài sản một phần 1/N; phần đó nhân tỷ lệ tín hiệu và (nếu có) mục tiêu biến động / biến động."""
    rows = {}
    for date in dates:
        signal = trend_signal(panel, date, params["lookbacks"]).dropna()
        size = pd.Series(1.0, index=signal.index)
        if params["sizing"] != "equal":
            vol = panel.vol(params["vol_window"]).iloc[row_at(panel.prices.index, date)].reindex(signal.index)
            size = (params["sizing"] / vol).clip(upper=3.0).fillna(0.0)
        w = signal * size / max(len(signal), 1)
        rows[date] = w / max(w.sum(), 1.0)  # không đòn bẩy
    return pd.DataFrame.from_dict(rows, orient="index").reindex(columns=panel.prices.columns).fillna(0.0)


def equal_risk(cov, iterations=200):
    """Tỷ trọng đóng góp rủi ro bằng nhau (tổng 1)."""
    s = cov.to_numpy()
    w = 1 / np.sqrt(np.diag(s))
    w /= w.sum()
    for _ in range(iterations):
        contribution = np.maximum(w * (s @ w), 1e-16)
        w = w * np.sqrt(contribution.mean() / contribution)
        w /= w.sum()
    return pd.Series(w, index=cov.index)


def parity_weights(panel, dates, params):
    """C: nghịch đảo biến động hoặc đóng góp rủi ro bằng nhau; lọc xu hướng thì phần bị loại là tiền mặt."""
    window = params["vol_window"]
    up = panel.prices > panel.prices.rolling(200, min_periods=190).mean()
    rows = {}
    for date in dates:
        i = row_at(panel.prices.index, date)
        vol = panel.vol(window).iloc[i].dropna()
        names = vol.index[vol > 0]
        if not len(names):
            continue
        if params["method"] == "erc":
            w = equal_risk(covariance(panel.returns, date, list(names), window, int(0.9 * window)))
        else:
            w = 1 / vol[names]
            w /= w.sum()
        if params["filter"] == "12m":
            w = w.where(trend_signal(panel, date, (12,)).reindex(w.index) > 0, 0.0)
        elif params["filter"] == "200d":
            w = w.where(up.iloc[i].reindex(w.index).astype(bool), 0.0)
        rows[date] = w
    return pd.DataFrame.from_dict(rows, orient="index").reindex(columns=panel.prices.columns).fillna(0.0)


def crypto_members(prices_long, dates, cfg, top_n):
    """{ngày: danh sách coin thanh khoản cao nhất tại ngày đó}."""
    universe = crypto_universe(prices_long, pd.DatetimeIndex(dates), {**cfg, "top_n": top_n})
    return {d: g["symbol"].tolist() for d, g in universe.groupby("date")}


def crypto_weights(panel, dates, params, members, max_weight=0.20):
    """D: rổ coin, xu hướng nhiều độ dài (ngày), nghịch đảo biến động, trần mỗi coin, co theo biến động mục tiêu."""
    window = params["vol_window"]
    rows = {}
    for date in dates:
        i = row_at(panel.prices.index, date)
        names = members.get(panel.prices.index[i], [])
        vol = panel.vol(window).iloc[i].reindex(names).dropna()
        vol = vol[vol > 0]
        w = pd.Series(dtype=float)
        if len(vol):
            w = cap_weights(1 / vol, 1.0, max_weight)
            w = w * trend_signal(panel, date, params["lookbacks"], "days").reindex(w.index).fillna(0.0)
            held = w[w > 0]
            if len(held):
                recent = panel.returns[held.index].iloc[max(i - window + 1, 0):i + 1].fillna(0.0)
                total = float((recent @ held).std() * np.sqrt(panel.periods))
                if total > params["target_vol"]:
                    w = w * params["target_vol"] / total
        rows[date] = w
    return pd.DataFrame.from_dict(rows, orient="index").reindex(columns=panel.prices.columns).fillna(0.0)


def grids():
    """{họ: danh sách bộ tham số}; bản lân cận = khác đúng một tham số."""
    b = [{"lookbacks": lb, "sizing": s, "vol_window": v, "universe": u}
         for u in ("tat_ca", "bo_UUP")
         for lb in ((1, 3, 6, 12), (3, 6, 12), (6, 12), (12,))
         for s, v in [("equal", 0), *[(t, w) for t in (0.10, 0.15) for w in (20, 60, 120)]]]
    c = [{"method": m, "vol_window": v, "filter": f, "universe": u}
         for u in UNIVERSES for m in ("inv_vol", "erc") for v in (60, 120, 252) for f in ("none", "12m", "200d")]
    d = [{"top_n": n, "lookbacks": lb, "target_vol": t, "vol_window": v}
         for n in (5, 10, 20) for lb in ((7, 14, 30, 60, 90, 180), (30, 90, 180), (90, 180))
         for t in (0.2, 0.4) for v in (30, 90)]
    return {"B": b, "C": c, "D": d}


def neighbors(params, grid):
    """Các bộ trong lưới khác `params` đúng một khóa."""
    return [g for g in grid if sum(g[k] != params[k] for k in params) == 1]
