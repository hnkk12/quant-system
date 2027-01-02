"""Đặc trưng V2 theo tháng: giao dịch nội bộ, bất ngờ lợi nhuận/doanh thu, phản ứng quanh công bố.

Tại ngày tín hiệu t: chỉ hồ sơ có ngày nộp < t và giá tới close của t.
`python -m features.events_v2` ghi processed/stocks_v2/features_new.parquet và coverage.csv.
"""
import sys

import numpy as np
import pandas as pd

from data.fundamentals import real_split
from data.insider import senior, v2_dir

from .fundamental import fundamental_features, split_factor

INSIDER = [f"{n}_{w}" for n in ("ins_buyers", "ins_sellers", "ins_net_mcap", "ins_officer_buy") for w in (90, 180)]
COLUMNS = ["date", "symbol", *INSIDER, "sue_eps", "sue_rev", "ann_ret", "days_since_ann"]
STALE_DAYS = 200
SUE_CLIP = 20.0  # giả định: độ lệch chuẩn gần 0 làm tỷ số vô nghĩa
INSIDER_FROM, INSIDER_TO = pd.Timestamp("2006-01-01"), pd.Timestamp("2026-10-01")  # phủ của ZIP: 2006q1-2026q3


def month_ends(calendar):
    s = pd.Series(calendar, index=calendar).sort_index()
    return pd.DatetimeIndex(s.groupby(s.index.to_period("M")).max())


def base_rows(membership, prices, dates):
    """(date, symbol): thành viên tại date và có giá đúng ngày đó."""
    have = prices.loc[prices["date"].isin(dates), ["date", "symbol"]]
    m = have.merge(membership, on="symbol")
    m = m[(m["start_date"] <= m["date"]) & (m["end_date"].isna() | (m["date"] < m["end_date"]))]
    return m[["date", "symbol"]].drop_duplicates().sort_values(["date", "symbol"]).reset_index(drop=True)


def _by_symbol(rows):
    """(mã, vị trí dòng, ngày) theo từng mã."""
    dates = rows["date"].to_numpy(dtype="datetime64[us]")
    for symbol, at in rows.groupby("symbol", sort=False).indices.items():
        yield symbol, at, dates[at]


def _days(delta):
    return delta / np.timedelta64(1, "D")


def insider_features(rows, trades, issuers, mcap, coverage=(INSIDER_FROM, INSIDER_TO)):
    """trades: cik, owner, relationship, title, filed, code, shares, price. mcap: date, symbol, market_cap."""
    t = issuers[["symbol", "cik"]].merge(trades, on="cik")
    t = t.assign(value=t["shares"] * t["price"].fillna(0) * np.where(t["code"] == "P", 1.0, -1.0),
                 senior=senior(t["relationship"].fillna(""), t["title"].fillna("")) & (t["code"] == "P"))
    trades_of = {s: g.sort_values("filed") for s, g in t.groupby("symbol")}
    out = rows.merge(mcap, on=["date", "symbol"], how="left")
    cap = out["market_cap"].to_numpy(dtype=float)
    result = {c: np.full(len(out), np.nan) for c in INSIDER}
    known = set(issuers["symbol"])
    for symbol, at, dates in _by_symbol(out):
        if symbol not in known:
            continue
        g = trades_of.get(symbol, t.iloc[:0])
        filed = g["filed"].to_numpy(dtype="datetime64[us]")
        owner, value, top = g["owner"].to_numpy(), g["value"].to_numpy(), g["senior"].to_numpy()
        buy = g["code"].to_numpy() == "P"
        for window in (90, 180):
            start = dates - np.timedelta64(window, "D")
            lo, hi = filed.searchsorted(start), filed.searchsorted(dates)
            for i, date, first, a, b in zip(at, dates, start, lo, hi):
                if first < np.datetime64(coverage[0]) or date > np.datetime64(coverage[1]):
                    continue
                side = buy[a:b]
                result[f"ins_buyers_{window}"][i] = len(set(owner[a:b][side]))
                result[f"ins_sellers_{window}"][i] = len(set(owner[a:b][~side]))
                result[f"ins_officer_buy_{window}"][i] = float(top[a:b].any())
                traded = value[a:b]
                # một giao dịch thị trường mở trên 25% vốn hóa là ghi sai số lượng (giả định)
                result[f"ins_net_mcap_{window}"][i] = traded[~(np.abs(traded) > 0.25 * cap[i])].sum() / cap[i]
    return rows.assign(**result)


def clean_prices(trades, issuers, prices, splits):
    """Giá trên Form 4 lệch hơn 3 lần so với close chưa chỉnh của ngày giao dịch (ghi nhầm tổng tiền, đơn vị):
    dùng close. BRK-B giữ nguyên vì giao dịch hạng A (giá gấp khoảng 1500 lần) là đúng."""
    close = prices[["date", "symbol", "close"]].sort_values("date")
    close = close.assign(raw=close["close"] * split_factor(splits, close["symbol"], close["date"]))
    one = issuers[issuers["symbol"] != "BRK-B"].drop_duplicates("cik")[["cik", "symbol"]]
    t = trades.merge(one, on="cik", how="left")
    t["row"] = np.arange(len(t))
    known = t.dropna(subset=["symbol", "trans_date"]).sort_values("trans_date")
    m = pd.merge_asof(known.astype({"trans_date": "datetime64[us]", "symbol": "str"}),
                      close[["date", "symbol", "raw"]].astype({"date": "datetime64[us]", "symbol": "str"}),
                      left_on="trans_date", right_on="date", by="symbol", tolerance=pd.Timedelta(days=7))
    bad = m[(m["raw"] > 0) & (m["price"] > 0) & ~(m["price"] / m["raw"]).between(1 / 3, 3)]
    price = trades["price"].to_numpy(dtype=float).copy()
    price[bad["row"].to_numpy()] = bad["raw"].to_numpy()
    return trades.assign(price=price)


def yoy_changes(quarters):
    """quarters: period_end, filed, value (một mã) -> period_end, known, change (so cùng quý năm trước)."""
    q = quarters.sort_values("period_end")
    prior = q.assign(period_end=q["period_end"] + pd.DateOffset(years=1))
    q = q.astype({"period_end": "datetime64[ns]"})
    prior = prior.astype({"period_end": "datetime64[ns]"})
    m = pd.merge_asof(q, prior, on="period_end", direction="nearest", tolerance=pd.Timedelta(days=20),
                      suffixes=("", "_prior")).dropna(subset=["value_prior"])
    return pd.DataFrame({"period_end": m["period_end"], "known": m[["filed", "filed_prior"]].max(axis=1),
                         "change": m["value"] - m["value_prior"]})


def surprise(rows, table):
    """table: symbol, period_end, filed, value. Thay đổi quý mới nhất / độ lệch chuẩn 8 thay đổi trước (>= 4)."""
    changes = {s: yoy_changes(g[["period_end", "filed", "value"]]) for s, g in table.groupby("symbol")}
    out = np.full(len(rows), np.nan)
    for symbol, at, dates in _by_symbol(rows):
        c = changes.get(symbol)
        if c is None:
            continue
        known = c["known"].to_numpy(dtype="datetime64[us]")
        end = c["period_end"].to_numpy(dtype="datetime64[us]")
        change = c["change"].to_numpy(dtype=float)
        for i, date in zip(at, dates):
            k = np.flatnonzero(known < date)
            if len(k) < 5 or _days(date - end[k[-1]]) > STALE_DAYS:
                continue
            past = k[-9:-1]
            # 8 quý liền trước: bỏ số quá cũ khi chuỗi có lỗ
            past = past[_days(end[k[-1]] - end[past]) < 800]
            if len(past) < 4:
                continue
            sd = change[past].std(ddof=1)
            if sd > 0:
                out[i] = np.clip(change[k[-1]] / sd, -SUE_CLIP, SUE_CLIP)
    return out


def reactions(announcements, prices, benchmark):
    """Mỗi lần công bố: end (phiên sau) và lợi suất vượt S&P 500 từ close phiên trước tới close phiên đó."""
    calendar = pd.DatetimeIndex(benchmark["date"]).sort_values()
    bench = benchmark.set_index("date")["adj_close"]
    a = announcements[["symbol", "filed"]].copy()
    day = calendar.searchsorted(a["filed"])  # phiên đầu tiên >= ngày nộp
    ok = (day >= 1) & (day + 1 < len(calendar))
    a, day = a[ok], day[ok]
    a["before"], a["end"] = calendar[day - 1], calendar[day + 1]
    close = prices.set_index(["date", "symbol"])["adj_close"]
    p0 = close.reindex(pd.MultiIndex.from_arrays([a["before"], a["symbol"]])).to_numpy()
    p1 = close.reindex(pd.MultiIndex.from_arrays([a["end"], a["symbol"]])).to_numpy()
    a["ret"] = p1 / p0 - bench.reindex(a["end"]).to_numpy() / bench.reindex(a["before"]).to_numpy()
    return a


def announcement_features(rows, announcements, prices, benchmark):
    a = reactions(announcements, prices, benchmark)
    done = {s: g.sort_values("filed") for s, g in a.groupby("symbol")}
    filed_all = {s: np.sort(g["filed"].to_numpy()) for s, g in announcements.groupby("symbol")}
    ret, since = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    for symbol, at, dates in _by_symbol(rows):
        filed = filed_all.get(symbol)
        if filed is None:
            continue
        filed = filed.astype("datetime64[us]")
        last = filed.searchsorted(dates) - 1
        age = np.where(last >= 0, _days(dates - filed[np.clip(last, 0, None)]), np.inf)
        since[at] = np.where(age <= STALE_DAYS, age, np.nan)
        g = done.get(symbol)
        if g is None:
            continue
        g_filed = g["filed"].to_numpy(dtype="datetime64[us]")
        g_end, g_ret = g["end"].to_numpy(dtype="datetime64[us]"), g["ret"].to_numpy(dtype=float)
        for i, date in zip(at, dates):
            # phản ứng chỉ biết khi phiên sau công bố đã đóng cửa ở hoặc trước date
            k = np.flatnonzero((g_filed < date) & (g_end <= date))
            if len(k) and _days(date - g_filed[k[-1]]) <= STALE_DAYS:
                ret[i] = g_ret[k[-1]]
    return ret, since


def market_caps(fundamentals, prices, splits, dates):
    return fundamental_features(fundamentals, prices, splits, dates)[["date", "symbol", "market_cap"]]


def build(membership, prices, benchmark, splits, fundamentals, eps, issuers, trades, announcements, dates, mcap=None):
    rows = base_rows(membership, prices, dates)
    if mcap is None:
        mcap = market_caps(fundamentals, prices, splits, dates)
    out = insider_features(rows, clean_prices(trades, issuers, prices, splits), issuers, mcap)
    real = splits[[real_split(r) for r in splits["ratio"]]] if len(splits) else splits
    e = eps.assign(value=eps["eps"] / split_factor(real, eps["symbol"], eps["filed"]))
    out["sue_eps"] = surprise(rows, e)
    out["sue_rev"] = surprise(rows, fundamentals[fundamentals["field"] == "revenue"])
    out["ann_ret"], out["days_since_ann"] = announcement_features(rows, announcements, prices, benchmark)
    return out[COLUMNS]


def coverage(features, membership, prices, fundamentals, dates):
    """Theo năm: % mã-tháng thành viên có giá, có chỉ tiêu (net_income nộp trong 200 ngày), và độ phủ đặc trưng."""
    priced = base_rows(membership, prices, dates)
    filed = {s: np.sort(g["filed"].to_numpy()) for s, g in
             fundamentals[fundamentals["field"] == "net_income"].groupby("symbol")}
    rows = []
    for d in dates:
        m = membership[(membership["start_date"] <= d) & (membership["end_date"].isna() | (d < membership["end_date"]))]
        have = sum(s in filed and (n := filed[s].searchsorted(np.datetime64(d))) > 0
                   and (d - pd.Timestamp(filed[s][n - 1])).days <= STALE_DAYS for s in m["symbol"].unique())
        rows.append((d.year, m["symbol"].nunique(), int((priced["date"] == d).sum()), have))
    c = pd.DataFrame(rows, columns=["year", "members", "priced", "with_fundamentals"]).groupby("year").sum()
    out = pd.DataFrame({"price_pct": c["priced"] / c["members"], "fundamentals_pct": c["with_fundamentals"] / c["members"]})
    have = features.drop(columns=["symbol", "date"]).notna().groupby(features["date"].dt.year).mean()
    out = out.join(have[["ins_buyers_180", "ins_net_mcap_180", "sue_eps", "sue_rev", "ann_ret"]])
    out["test_ok"] = out["price_pct"] >= 0.8
    return (out * 1.0).round(3)


def run(step="all"):
    """step "mcap" chỉ tính và lưu vốn hóa (bước chậm nhất); "all" dùng lại mcap.parquet nếu đã có."""
    v = v2_dir()
    read = lambda name, **kw: pd.read_parquet(v / f"{name}.parquet", **kw)
    prices = read("prices", columns=["date", "symbol", "close", "adj_close", "volume"])
    benchmark, membership = read("benchmark"), read("membership")
    fundamentals = read("fundamentals")
    dates = month_ends(pd.DatetimeIndex(benchmark["date"]))
    dates = dates[(dates >= "2006-01-01") & (dates <= benchmark["date"].max())]
    cache = v / "mcap.parquet"
    if step == "mcap" or not cache.exists():
        market_caps(fundamentals, prices, read("splits"), dates).to_parquet(cache, index=False)
        if step == "mcap":
            return
    trades = read("insider_trades", columns=["cik", "owner", "relationship", "title", "trans_date", "filed", "code",
                                             "shares", "price"])
    out = build(membership, prices, benchmark, read("splits"), fundamentals, read("eps"), read("issuers"), trades,
                read("announcements"), dates, read("mcap"))
    out.to_parquet(v / "features_new.parquet", index=False)
    table = coverage(out, membership, prices, fundamentals, dates)
    table.to_csv(v / "coverage.csv")
    print(len(out), "dòng", out["date"].min(), out["date"].max())
    print(table.to_string())


if __name__ == "__main__":
    run(*sys.argv[1:])
