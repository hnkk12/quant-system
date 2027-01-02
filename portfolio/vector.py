"""Backtest vector hóa cho danh mục ít tài sản (ETF, coin), chỉ long, tiền mặt hưởng lãi.

Tín hiệu tại close ngày t được khớp ở close phiên t+delay; giữa hai lần cân tỷ trọng tự trôi theo giá.
"""
import numpy as np
import pandas as pd


def run(weights, prices, rf, rate, delay=1, haircut=None, events=None):
    """weights: [ngày tín hiệu x tài sản]; prices: [ngày x tài sản] adj_close; rf: lãi mỗi phiên trên lịch prices;
    rate: phí trên mỗi đơn vị giá trị giao dịch. haircut: tài sản hết giá trước cuối bảng thì vị thế đang giữ mất thêm
    tỷ lệ này ở ngày giá cuối; events (list) nhận (tài sản, ngày) của mỗi lần như vậy. Trả (đường vốn từ phiên khớp đầu tiên, turnover một chiều/năm)."""
    weights = weights.reindex(columns=prices.columns).fillna(0.0)
    if (weights < -1e-12).any().any() or (weights.sum(axis=1) > 1 + 1e-9).any():
        raise ValueError("tỷ trọng phải >= 0 và tổng <= 1")
    days = prices.index
    p = prices.ffill().to_numpy(dtype=float)
    cash = np.cumprod(1 + rf.reindex(days).fillna(0.0).to_numpy())
    pos = days.searchsorted(weights.index, side="right") - 1 + delay
    keep = (pos < len(days)) & (pos >= 0)
    w, pos = weights.to_numpy(dtype=float)[keep], pos[keep]
    if not len(pos):
        raise ValueError("không có ngày khớp nào")
    equity = np.full(len(days), np.nan)
    has = np.isfinite(prices.to_numpy(dtype=float))
    last = len(days) - 1 - np.argmax(has[::-1], axis=0)
    dead = has.any(axis=0) & (last < len(days) - 1)
    value, held, cash_held, traded = 1.0, np.zeros(p.shape[1]), 1.0, []
    ends = np.r_[pos[1:], len(days) - 1]
    for k, (start, end) in enumerate(zip(pos, ends)):
        target = np.where(np.isfinite(p[start]), w[k], 0.0)  # chưa có giá thì không mua
        turnover = np.abs(target - held).sum()
        if haircut is not None:
            target = np.where(dead & (last < start), 0.0, target)  # đã ngừng giao dịch thì không mua
            turnover = np.abs(target - held).sum()
        traded.append(turnover)
        value *= 1 - rate * turnover
        rel = np.where(target > 0, p[start:end + 1] / np.where(np.isfinite(p[start]), p[start], 1.0), 1.0)
        assets = rel * target
        if haircut is not None:
            for j in np.flatnonzero(dead & (target > 0) & (last >= start) & (last <= end)):
                assets[last[j] - start:, j] *= 1 - haircut
                if events is not None:
                    events.append((prices.columns[j], days[last[j]]))
        money = (1 - target.sum()) * cash[start:end + 1] / cash[start]
        total = assets.sum(axis=1) + money
        equity[start:end + 1] = value * total
        value *= total[-1]
        held = assets[-1] / total[-1]
    out = pd.Series(equity, index=days).iloc[pos[0]:]
    years = max((out.index[-1] - out.index[0]).days / 365.25, 1e-9)
    return out, float(sum(traded[1:]) / 2 / years)
