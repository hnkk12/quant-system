"""Họ H: mua spot, bán khống hợp đồng vĩnh viễn cùng số lượng để ăn funding (CHUONG_TRINH_QUY.md, "Vòng 3").

Mỗi 1 danh nghĩa dùng 1,5 vốn (1 spot, 0,5 ký quỹ, ký quỹ không hưởng lãi). Quyết định ở close ngày t chỉ dùng
funding tới ngày t-1-delay. Ngày hợp đồng có volume 0 là không giao dịch được: đóng cả hai chân theo giá spot,
không tính funding.
"""
import numpy as np
import pandas as pd

from features.universe import excluded_crypto

MARGIN = 0.5
DRIFT = 0.05
MAINTENANCE = 0.01
LIQUIDATION_FEE = 0.005
SPOT_FEE, FUTURES_FEE = 0.0015, 0.0010
OPEN_OVER_RF = 0.05
MAX_COIN = 0.20
MAJORS = ("BTCUSDT", "ETHUSDT")
VARIANTS = {"H1": {"code": "H1", "coins": 2, "filter": False}, "H2": {"code": "H2", "coins": 2, "filter": True},
            "H3": {"code": "H3", "coins": 10, "filter": True}}


class Data:
    """Ma trận [ngày, coin] của spot, futures và funding."""

    def __init__(self, spot, futures, funding, rf, universe_cfg):
        def wide(t, column):
            return t.pivot(index="date", columns="symbol", values=column).sort_index()

        symbols = sorted(set(futures["symbol"]) & set(spot["symbol"]))
        symbols = [s for s in symbols if s not in excluded_crypto(symbols, universe_cfg)]
        days = pd.DatetimeIndex(sorted(set(futures["date"])))
        self.days = days
        self.spot = wide(spot, "close").reindex(index=days, columns=symbols)
        self.close = wide(futures, "close").reindex(index=days, columns=symbols)
        self.high = wide(futures, "high").reindex(index=days, columns=symbols)
        self.live = wide(futures, "volume").reindex(index=days, columns=symbols) > 0
        daily = funding.groupby(["date", "symbol"])["funding_rate"].sum().unstack()
        self.funding = daily.reindex(index=days, columns=symbols)
        self.rf = rf.reindex(rf.index.union(days)).ffill().reindex(days).fillna(0)  # lãi mỗi ngày lịch
        dollar = wide(spot, "close") * wide(spot, "volume")
        self.volume = dollar.rolling("30D", min_periods=1).mean().reindex(index=days, columns=symbols)
        # funding trung bình 7 ngày, quy năm; chỉ tính ngày hợp đồng giao dịch được
        self.carry = self.funding.where(self.live).rolling(7, min_periods=7).mean() * 365

    def members(self, coins):
        """[ngày x coin] bool: rổ được xét. 2 coin: BTC, ETH; 10 coin: thanh khoản nhất, chốt cuối mỗi tháng."""
        out = pd.DataFrame(False, index=self.days, columns=self.spot.columns)
        if coins == 2:
            out[[c for c in MAJORS if c in out.columns]] = True
            return out
        ends = pd.Series(self.days, index=self.days).groupby(self.days.to_period("M")).max()
        for end in ends:
            top = self.volume.loc[end][self.live.loc[end] & self.spot.loc[end].notna()].nlargest(coins).index
            later = self.days[(self.days > end) & (self.days <= end + pd.offsets.MonthEnd(1))]
            out.loc[later, top] = True
        return out


def simulate(data, params, start, cost=1.0, delay=0):
    """Trả DataFrame theo ngày: equity, on_exchange (spot + ký quỹ) / equity, margin / equity; attrs liquidations."""
    days = data.days[data.days >= pd.Timestamp(start)]
    index = data.days.get_indexer(days)
    member = data.members(params["coins"]).to_numpy()
    spot, fut = data.spot.to_numpy(float), data.close.to_numpy(float)
    high, funding = data.high.to_numpy(float), data.funding.fillna(0).to_numpy(float)
    live, carry = data.live.to_numpy(bool), data.carry.to_numpy(float)
    rf, rf_year = data.rf.to_numpy(float), data.rf.to_numpy(float) * 365
    n = spot.shape[1]
    qty, margin, mark_s, mark_f = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    wanted = np.zeros(n, dtype=bool)  # trạng thái mở/đóng của luật lọc
    cash, rows, liquidations = 1.0, [], 0
    fee_s, fee_f = SPOT_FEE * cost, FUTURES_FEE * cost
    for i in index:
        cash *= 1 + rf[i]
        held = np.flatnonzero(qty > 0)
        for j in held:
            q = qty[j]
            price_s = spot[i, j] if np.isfinite(spot[i, j]) else mark_s[j]
            if not live[i, j] or not np.isfinite(spot[i, j]):  # hợp đồng ngừng: đóng cả hai theo giá spot
                margin[j] += q * (mark_f[j] - price_s)
                cash += margin[j] + q * price_s * (1 - fee_s) - q * price_s * fee_f
                qty[j] = margin[j] = 0.0
                continue
            if margin[j] + q * (mark_f[j] - high[i, j]) <= MAINTENANCE * q * high[i, j]:  # thanh lý chân short
                liquidations += 1
                left = margin[j] + q * (mark_f[j] - high[i, j]) - LIQUIDATION_FEE * q * high[i, j]
                cash += max(left, 0.0) + q * price_s * (1 - fee_s)
                qty[j] = margin[j] = 0.0
                continue
            margin[j] += q * (mark_f[j] - fut[i, j]) + funding[i, j] * q * fut[i, j]
            mark_s[j], mark_f[j] = price_s, fut[i, j]
        equity = cash + float(qty @ mark_s) + margin.sum()

        signal = i - 1 - delay  # quyết định bằng funding tới ngày này
        if signal >= 0:
            if params["filter"]:
                value = carry[signal]
                wanted = np.where(value > rf_year[signal] + OPEN_OVER_RF, True, wanted)
                wanted = np.where((value < rf_year[signal]) | ~np.isfinite(value), False, wanted)
                state = wanted & member[i]
            else:
                state = member[i]
            state = state & live[i] & np.isfinite(spot[i]) & np.isfinite(fut[i])
            count = int(state.sum())
            slot = 0.5 if params["coins"] == 2 else min(1 / count, MAX_COIN) if count else 0.0
            for j in np.flatnonzero(state | (qty > 0)):
                price_s, price_f = (spot[i, j], fut[i, j]) if state[j] else (mark_s[j], mark_f[j])
                notional = slot * equity / (1 + MARGIN) if state[j] else 0.0
                current = qty[j] * price_s
                if state[j] and qty[j] > 0:
                    drift = abs(current / notional - 1) > DRIFT or abs(margin[j] / (qty[j] * price_f) - MARGIN) > DRIFT
                    if not drift:
                        continue
                new_qty = notional / price_s
                change = new_qty - qty[j]
                cost_paid = abs(change) * (price_s * fee_s + price_f * fee_f)
                cash -= change * price_s + (new_qty * price_f * MARGIN - margin[j]) + cost_paid
                qty[j], margin[j], mark_s[j], mark_f[j] = new_qty, new_qty * price_f * MARGIN, price_s, price_f
        invested = float(qty @ mark_s) + margin.sum()
        equity = cash + invested
        rows.append((equity, invested / equity, margin.sum() / equity))
    out = pd.DataFrame(rows, index=days, columns=["equity", "on_exchange", "margin"])
    out.attrs["liquidations"] = liquidations
    return out
