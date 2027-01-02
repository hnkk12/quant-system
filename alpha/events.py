"""Họ I: mỗi thứ Sáu giữ 50 mã S&P 500 điểm cao nhất trong số đã công bố lợi nhuận trong 60 ngày qua.

Đặc trưng tính bằng chính hàm của features/events_v2.py: chỉ hồ sơ nộp trước ngày tín hiệu, giá tới close ngày đó.
"""
import numpy as np
import pandas as pd

from data.fundamentals import real_split
from engine.types import CASH, WEIGHT_COLUMNS
from features.events_v2 import announcement_features, base_rows, surprise
from features.fundamental import split_factor
from portfolio.construct import select

VARIANTS = {"I1": {"code": "I1", "score": "ann_ret", "n": 50, "window": 60},
            "I2": {"code": "I2", "score": "ann_ret+sue_eps", "n": 50, "window": 60}}
MAX_SECTOR = 0.30


def neighbors(params):
    return [{**params, "n": n} for n in (30, 70)] + [{**params, "window": w} for w in (40, 90)]


def fridays(calendar):
    """Phiên cuối mỗi tuần."""
    s = pd.Series(calendar, index=calendar).sort_index()
    return pd.DatetimeIndex(s.groupby(s.index.to_period("W-SUN")).max())


def table(membership, prices, benchmark, splits, eps, announcements, dates):
    """date, symbol, sector, ann_ret, days_since_ann, sue_eps cho thành viên có giá tại mỗi ngày."""
    rows = base_rows(membership, prices, dates)
    real = splits[[real_split(r) for r in splits["ratio"]]] if len(splits) else splits
    values = eps.assign(value=eps["eps"] / split_factor(real, eps["symbol"], eps["filed"]))
    rows["sue_eps"] = surprise(rows, values)
    rows["ann_ret"], rows["days_since_ann"] = announcement_features(rows, announcements, prices, benchmark)
    sectors = membership.sort_values("start_date").groupby("symbol")["sector"].last()
    rows["sector"] = rows["symbol"].map(sectors).fillna("Unknown")
    return rows


def scores(features, params):
    """date, symbol, score: chỉ mã công bố trong `window` ngày và đủ số liệu của bản."""
    f = features[features["days_since_ann"] <= params["window"]]
    columns = params["score"].split("+")
    f = f.dropna(subset=columns)
    ranks = f.groupby("date")[columns].rank(pct=True)
    return f[["date", "symbol", "sector"]].assign(score=ranks.mean(axis=1))


def weights(features, params, drop=()):
    """Chia đều 1/n cho n mã điểm cao nhất, trần ngành 30%; thiếu mã thì phần còn lại là tiền mặt."""
    n = params["n"]
    ranked = scores(features[~features["symbol"].isin(drop)], params)
    ranked = ranked.sort_values(["date", "score", "symbol"], ascending=[True, False, True])
    groups = dict(tuple(ranked.groupby("date")))
    rows = []
    for date in pd.DatetimeIndex(np.sort(features["date"].unique())):
        g = groups.get(date)
        chosen = [] if g is None else select(g["symbol"].tolist(), set(), n, sectors=dict(zip(g["symbol"], g["sector"])),
                                             max_per_sector=int(MAX_SECTOR * n + 1e-9))
        rows += [(date, s, 1 / n) for s in sorted(chosen)] or [(date, CASH, 0.0)]
    out = pd.DataFrame(rows, columns=WEIGHT_COLUMNS)
    out["signal_date"] = out["signal_date"].astype("datetime64[ns]")
    return out


def equal_universe(features, dates):
    """Mốc phụ: chia đều mọi mã trong vũ trụ tại các ngày `dates`."""
    f = features[features["date"].isin(dates)]
    weight = 1 / f.groupby("date")["symbol"].transform("size")
    out = pd.DataFrame({"signal_date": f["date"].astype("datetime64[ns]"), "symbol": f["symbol"], "weight": weight})
    return out.reset_index(drop=True)
