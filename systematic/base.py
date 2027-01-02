"""Vòng M, dữ liệu nền: bảng [ngày, mã], lịch tuần, thành viên, số liệu tài chính biết tại từng tuần.

Mặc định cắt trước holdout. `live=True` (chỉ cho chạy hằng ngày) đọc tới hôm nay.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from data import io
from data.config import ROOT
from evaluation import methods as m
from features import fundamental as ff

CACHE = ROOT / ".cache" / "systematic"
OUT = ROOT / "report" / "lab" / "m"
START = pd.Timestamp("2010-01-01")
FLOW = ["revenue", "gross_profit", "operating_income", "net_income", "cfo", "capex"]
STOCK = ["equity", "total_assets", "shares"]


def week_ends(index, start=START):
    """Phiên cuối của mỗi tuần. Tuần cuối cùng chỉ tính khi đã có phiên của tuần sau hoặc phiên cuối là thứ Sáu."""
    days = pd.Series(index, index)
    last = days.groupby(index.to_period("W-FRI")).max()
    if len(last) and index[-1].weekday() != 4:
        last = last.iloc[:-1]
    return pd.DatetimeIndex(last[last >= start])


def member_mask(index, columns, membership):
    out = np.zeros((len(index), len(columns)), bool)
    where = {s: k for k, s in enumerate(columns)}
    for q in membership.itertuples():
        if q.symbol in where:
            a = index.searchsorted(q.start_date)
            b = len(index) if pd.isna(q.end_date) else index.searchsorted(q.end_date)
            out[a:b, where[q.symbol]] = True
    return out


def filings_at(filed, splits, days):
    """{trường: bảng [ngày, mã]}: tổng 4 quý gần nhất và số cuối kỳ, chỉ dùng hồ sơ nộp TRƯỚC ngày đó."""
    filings = ff._Filings(filed)
    rows = {k: {} for k in FLOW + STOCK}
    for day in days:
        t, ends = ff._at(filings, day)
        if t.empty:
            continue
        for k in FLOW + ["equity", "total_assets"]:
            rows[k][day] = t[k]
        factor = ff.split_factor(splits, t.index, ends.reindex(t.index).fillna(day)) if ends is not None else 1.0
        rows["shares"][day] = t["shares_outstanding"] * factor
    return {k: pd.DataFrame(v).T for k, v in rows.items()}


def load(live=False, since=None):
    """`since` (chỉ khi live): bỏ giá cũ cho nhẹ; tuần cuối cùng là phiên mới nhất dù tuần chưa hết.

    Không có bảng nào ở đây nhìn quá ngày của dòng đó."""
    cut = pd.Timestamp.max if live else io.holdout_start()
    p = m.table("prices")
    p = p[(p["date"] < cut) & (p["date"] >= (since or pd.Timestamp(0)))]
    membership = m.table("membership")
    wide = {c: p.pivot(index="date", columns="symbol", values=c).astype(np.float32)
            for c in ("open", "high", "low", "close", "adj_close", "volume")}
    index, columns = wide["close"].index, wide["close"].columns
    bench = m.table("benchmark").set_index("date")["adj_close"].reindex(index)
    mcap = m.table("mcap")
    mcap = mcap[mcap["date"] < cut].pivot(index="date", columns="symbol", values="market_cap")
    # vốn hóa chỉ có cuối tháng: giữa tháng nhân theo giá chưa điều chỉnh cổ tức
    base = wide["close"].reindex(mcap.index).reindex(columns=mcap.columns)
    ratio = mcap / base
    if live:  # ngày cuối có thể thiếu vài mã: dùng số cổ phiếu của lần tính trước, tối đa hai lần
        ratio = ratio.ffill(limit=2)
    shares = ratio.reindex(index, method="ffill", limit=45).reindex(columns=columns)
    d = SimpleNamespace(**wide, index=index, columns=columns, bench=bench, live=live, membership=membership)
    d.mcap = (shares * wide["close"]).astype(np.float32)
    # giá trong bảng đã chia theo mọi lần tách SAU đó; nhân lại để có mức giá người mua thấy đúng ngày ấy
    factor = np.ones(d.close.shape, np.float32)
    where = {s: k for k, s in enumerate(columns)}
    for s in m.table("splits").itertuples():
        if s.symbol in where:
            factor[:index.searchsorted(s.date), where[s.symbol]] *= s.ratio
    d.factor = pd.DataFrame(factor, index, columns)
    d.member = member_mask(index, columns, membership) & wide["close"].notna().to_numpy()
    d.sector = membership.sort_values("start_date").groupby("symbol")["sector"].last().reindex(columns).fillna("Unknown")
    d.ret = wide["adj_close"].astype(float).pct_change(fill_method=None)
    d.weeks = week_ends(index)
    if live:
        first = index[min(len(index) - 1, 300)]
        d.weeks = d.weeks[d.weeks >= first].union(index[-1:])
    return d


def fundamentals(d, jobs=6):
    """Bảng tuần của số liệu tài chính, lưu đệm cho phần nghiên cứu."""
    path = CACHE / "fundamentals.pkl"
    if not d.live and path.exists():
        return pd.read_pickle(path)
    filed, splits = m.table("fundamentals"), m.table("splits")
    if not d.live:
        filed, splits = filed[filed["filed"] < io.holdout_start()], splits
    chunks = np.array_split(d.weeks, max(1, min(24, len(d.weeks) // 10)))
    parts = Parallel(jobs)(delayed(filings_at)(filed[filed["filed"] < c[-1]], splits, c) for c in chunks if len(c))
    out = {k: pd.concat([q[k] for q in parts]).reindex(index=d.weeks, columns=d.columns).astype(float)
           for k in FLOW + STOCK}
    if not d.live:
        CACHE.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(out, path)
    return out


if __name__ == "__main__":
    import time
    t = time.time()
    d = load()
    f = fundamentals(d)
    print(len(d.weeks), d.weeks[0], d.weeks[-1], d.close.shape, f"{time.time() - t:.0f}s")
    at = d.index.get_indexer(d.weeks)
    n = d.member[at].sum(1)
    out = pd.DataFrame({"mã": n, "có vốn hóa": (d.mcap.notna().to_numpy() & d.member)[at].sum(1),
                        "có doanh thu": (f["revenue"].notna().to_numpy() & d.member[at]).sum(1)}, d.weeks)
    print(out.groupby(out.index.year).mean().round(0))
