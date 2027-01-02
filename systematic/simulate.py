"""Chạy danh mục theo tuần trên lãi ngày: quyết định ở đóng cửa t, khớp ở đóng cửa t+1, tính lãi từ t+2.

Tỷ trọng trôi theo giá giữa hai lần cân. Trả lãi ngày đã trừ phí, kèm phí và phí vay để dựng lại mức phí gấp đôi.
"""
import numpy as np
import pandas as pd

from data.config import load_config
from portfolio import core

from . import base, optimize


def unit_cost():
    c = load_config("costs")["stocks"]
    return (c["half_spread_bps"] + c["sec_fee_sell_bps"] / 2) / 1e4


def run(d, at, weeks, decide, cost=None, funded=False):
    """decide(w, tỷ trọng đang giữ) -> tỷ trọng mới hoặc None (không giao dịch). funded: danh mục chỉ mua, tổng 1."""
    cost = unit_cost() if cost is None else cost
    r = np.nan_to_num(d.ret.to_numpy(float))
    h = np.zeros(r.shape[1])
    rows, book = [], {}
    for w in weeks:
        a = at[w] + 1
        b = at[w + 1] + 1 if w + 1 < len(at) else len(r) - 1
        if b >= len(r):
            b = len(r) - 1
        if a >= len(r):
            break
        # phiên khớp a: danh mục cũ còn ăn lãi tới đóng cửa a (đã tính ở vòng trước), rồi mới đổi
        new = decide(w, h)
        turnover = 0.0
        if new is not None:
            turnover = float(np.abs(new - h).sum())
            h = new.copy()
        book[w] = h.copy()
        for t in range(a + 1, b + 1):
            pnl = float(h @ r[t])
            fee = turnover * cost
            borrow = -h[h < 0].sum() * optimize.BORROW / 252
            rows.append((d.index[t], pnl - fee - borrow, fee, borrow, turnover, np.abs(h).sum(), h.sum()))
            turnover = 0.0
            h = h * (1 + r[t]) / (1 + pnl)
    return pd.DataFrame(rows, columns=["date", "ret", "fee", "borrow", "turnover", "gross", "net"]).set_index("date"), book


def core_targets(d, e, issuers):
    """{tuần: danh mục 50 công ty lớn}, chỉ ở tuần cuối đầu tiên của mỗi quý mới."""
    out, last = {}, None
    for w, day in enumerate(e.weeks):
        quarter = (day.year, day.quarter)
        if quarter != last:
            last = quarter
            cap = pd.Series(np.where(e.member[w], e.cap[w], np.nan), d.columns).dropna()
            if len(cap) >= 100:
                out[w] = core.weights(core.one_per_company(cap, issuers)).reindex(d.columns).fillna(0).to_numpy()
    return out


def issuers():
    return base.m.table("issuers").drop_duplicates("symbol", keep="last").set_index("symbol")["cik"].to_dict()


def core_path(d, e, weeks, targets):
    """Danh mục 50 công ty lớn, cân mỗi quý. Trả (lãi ngày, {tuần: tỷ trọng đang giữ sau quyết định})."""
    first = max(w for w in targets if w <= weeks[0])
    def decide(w, h):
        return targets.get(w) if w != weeks[0] else targets[first]
    return run(d, e.at, weeks, decide, funded=True)


def long_short(d, model, score, weeks):
    e, n, status = model.e, len(model.e.sectors), {}
    cost = unit_cost()
    def decide(w, h):
        x, f, s = model.at(w)
        out, status[w] = optimize.long_short(score[w], h, e.member[w] & np.isfinite(s), x, f, s, e.names, n, cost)
        return out
    path, book = run(d, e.at, weeks, decide)
    return path, book, status


def long_only(d, model, score, weeks, core_book):
    e, n, status = model.e, len(model.e.sectors), {}
    cost = unit_cost()
    def decide(w, h):
        x, f, s = model.at(w)
        out, status[w] = optimize.long_only(score[w], h, core_book[w], e.member[w] & np.isfinite(s), x, f, s, e.names, n, cost)
        return out
    path, book = run(d, e.at, weeks, decide, funded=True)
    return path, book, status


def summary(path, periods=252, extra_cost=0.0):
    """extra_cost=1: phí và phí vay gấp đôi."""
    r = path["ret"] - extra_cost * (path["fee"] + path["borrow"])
    level = (1 + r).cumprod()
    years = len(r) / periods
    sd = r.std(ddof=1) * np.sqrt(periods)
    return {"cagr": float(level.iloc[-1] ** (1 / years) - 1), "vol": float(sd),
            "sharpe": float(r.mean() * periods / sd) if sd > 0 else 0.0,
            "max_drawdown": float((1 - level / level.cummax().clip(lower=1)).max()),
            "turnover_year": float(path["turnover"].sum() / years), "fee_year": float((path["fee"] + path["borrow"]).sum() / years),
            "gross": float(path["gross"].mean())}
