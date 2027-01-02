"""Cổng chất lượng (PLAN mục 4). Mỗi cổng trả DataFrame lỗi: gate, table, symbol, date, detail.

Nhảy giá và ngày hổng đã kiểm từng trường hợp ghi ở data/reviewed.csv
(gate, table, symbol, date, verdict = that | loi | sua_adj, evidence). `loi` = dữ liệu sai, dòng đó bị bỏ khi build;
`sua_adj` = adj_close trước ngày đó bị điều chỉnh sai, sửa để lợi nhuận adj ngày đó bằng lợi nhuận close.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .schema import TABLES

REVIEWED = Path(__file__).with_name("reviewed.csv")
ISSUE = ["gate", "table", "symbol", "date", "detail"]
# công thức gốc (PLAN 6.1) cần các field này; gross_profit, operating_income chỉ báo cáo
REQUIRED = ["net_income", "equity", "shares_outstanding", "revenue", "cfo", "capex"]


def issues(rows):
    return pd.DataFrame(rows, columns=ISSUE)


def load_reviewed(path=REVIEWED):
    cols = ["gate", "table", "symbol", "date", "verdict", "evidence"]
    if not Path(path).exists():
        return pd.DataFrame(columns=cols).astype({"date": "datetime64[us]"})
    df = pd.read_csv(path, parse_dates=["date"], keep_default_na=False)
    if not df["verdict"].isin(["that", "loi", "sua_adj"]).all() or (df["evidence"].str.strip() == "").any():
        raise ValueError(f"{path}: verdict phải là that|loi|sua_adj và evidence không được trống")
    return df


def apply_reviewed(df, table, reviewed):
    """Bỏ dòng `loi`, sửa `sua_adj`. Với fundamentals, `date` là period_end của số cổ phiếu bị bỏ."""
    r = reviewed[reviewed["table"] == table]
    if table == "fundamentals":
        bad = r[r["verdict"] == "loi"]
        drop = (df["field"] == "shares_outstanding") & pd.MultiIndex.from_frame(df[["symbol", "period_end"]]).isin(
            list(zip(bad["symbol"], bad["date"])))
        return df[~drop].reset_index(drop=True)
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    for c in r[r["verdict"] == "sua_adj"].itertuples():
        g = df[df["symbol"] == c.symbol]
        at = g.index[g["date"] == c.date]
        if len(at) == 0 or at[0] == g.index[0]:
            continue
        i = at[0]
        factor = (df.at[i, "adj_close"] / df.at[i, "close"]) / (df.at[i - 1, "adj_close"] / df.at[i - 1, "close"])
        df.loc[g.index[g.index < i], "adj_close"] *= factor
    bad = r[r["verdict"] == "loi"]
    drop = pd.MultiIndex.from_frame(df[["symbol", "date"]]).isin(list(zip(bad["symbol"], bad["date"])))
    return df[~drop].sort_values(["date", "symbol"]).reset_index(drop=True)


def check_duplicates(df, table):
    key = TABLES[table][2]
    d = df[df.duplicated(key)]
    return issues([("trùng khóa", table, getattr(r, "symbol", ""), getattr(r, "date", pd.NaT), str(key))
                   for r in d.itertuples()])


def check_prices(df, table):
    cols = ["open", "high", "low", "close", "adj_close"]
    bad = df[(df[cols] <= 0).any(axis=1) | df[cols].isna().any(axis=1) | (df["volume"] < 0)]
    return issues([("giá âm/0/thiếu", table, r.symbol, r.date, f"o={r.open} c={r.close} adj={r.adj_close}")
                   for r in bad.itertuples()])


def jumps(df, table, threshold):
    d = df.sort_values(["symbol", "date"])
    ret = d.groupby("symbol")["adj_close"].pct_change()
    hit = ret.abs() > threshold
    return issues([("nhảy giá", table, s, t, f"{r:+.1%}") for s, t, r in zip(d["symbol"][hit], d["date"][hit], ret[hit])])


def gaps(df, table, calendar, max_gap):
    """Số ngày lịch giao dịch bị thiếu liền nhau > max_gap; date = ngày đầu tiên có giá lại."""
    pos = pd.Series(range(len(calendar)), index=calendar)
    d = df[df["date"].isin(calendar)].sort_values(["symbol", "date"])
    missing = d["date"].map(pos).groupby(d["symbol"]).diff() - 1
    hit = missing > max_gap
    return issues([("ngày hổng", table, s, t, f"thiếu {int(n)} ngày") for s, t, n in
                   zip(d["symbol"][hit], d["date"][hit], missing[hit])])


def unreviewed(found, reviewed):
    """Bỏ các trường hợp đã kiểm và kết luận là thật."""
    gate = {"nhảy giá": "jump", "ngày hổng": "gap", "vốn hóa": "cap", "số cổ phiếu nhảy": "shares", "thiếu vốn hóa": "no_cap", "mất mã": "lost"}
    ok = {(r.gate, r.table, r.symbol, r.date) for r in reviewed.itertuples() if r.verdict == "that"}
    keep = [(gate.get(r.gate), r.table, r.symbol, r.date) not in ok for r in found.itertuples()]
    return found[pd.Series(keep, index=found.index, dtype=bool)]


def fundamental_coverage(fundamentals, membership, prices, start, end, max_age_days=200):
    """Mỗi cuối quý: tỷ lệ thành viên (có giá) có field nộp trước ngày đó và còn mới.

    Field lũy kế theo quý cần đủ 4 quý trong 400 ngày; field tại thời điểm cần 1 giá trị.
    """
    flow = {"net_income", "revenue", "cfo", "capex", "gross_profit", "operating_income"}
    priced = prices[["date", "symbol"]]
    rows = []
    for t in pd.date_range(start, end, freq="QE"):
        m = membership[(membership["start_date"] <= t) & (membership["end_date"].isna() | (t < membership["end_date"]))]
        recent = priced[(priced["date"] <= t) & (priced["date"] > t - pd.Timedelta(days=10))]["symbol"]
        members = set(m["symbol"]) & set(recent)
        f = fundamentals[(fundamentals["filed"] < t) & (fundamentals["period_end"] > t - pd.Timedelta(days=400))
                         & fundamentals["symbol"].isin(members)]
        fresh = f[f["period_end"] > t - pd.Timedelta(days=max_age_days)]
        count = f.groupby(["field", "symbol"]).size()
        row = {"date": t, "members": int(((m["symbol"].nunique()))), "priced": len(members)}
        for field in sorted(flow | {"equity", "total_assets", "shares_outstanding"}):
            have = set(fresh[fresh["field"] == field]["symbol"])
            if field in flow and field in count.index.get_level_values(0):
                have &= set(count[field][count[field] >= 4].index)
            row[field] = len(have) / len(members) if members else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def market_caps(fundamentals, membership, prices, splits, start):
    """Cuối mỗi quý, mỗi thành viên có giá: số cổ phiếu nộp gần nhất trước ngày đó, vốn hóa theo HOP_DONG."""
    shares = fundamentals[fundamentals["field"] == "shares_outstanding"].sort_values(["filed", "period_end"])
    rows = []
    for t in pd.date_range(start, prices["date"].max(), freq="QE"):
        m = membership[(membership["start_date"] <= t) & (membership["end_date"].isna() | (t < membership["end_date"]))]
        near = prices[(prices["date"] <= t) & (prices["date"] > t - pd.Timedelta(days=10))]
        close = near.sort_values("date").groupby("symbol")["close"].last()
        last = shares[(shares["filed"] < t) & (shares["period_end"] > t - pd.Timedelta(days=400))]
        last = last.groupby("symbol").tail(1).set_index("symbol")
        for symbol in sorted(set(m["symbol"]) & set(close.index) & set(last.index)):
            r = last.loc[symbol]
            later = splits[(splits["symbol"] == symbol) & (splits["date"] > r["period_end"])]["ratio"]
            count = r["value"] * later.prod()
            rows.append((symbol, t, count, close[symbol] * count))
    return pd.DataFrame(rows, columns=["symbol", "date", "shares", "cap"])


def check_market_cap(caps, low, high, max_step):
    """Vốn hóa ngoài khoảng, hoặc số cổ phiếu (đã quy split) đổi hơn max_step lần giữa hai quý."""
    caps = caps.sort_values(["symbol", "date"])
    step = caps["shares"] / caps.groupby("symbol")["shares"].shift()
    out = caps[~caps["cap"].between(low, high)]
    near = caps.groupby("symbol")["date"].diff().dt.days <= 100  # không so qua quãng rời chỉ số
    jumped = caps[near & ((step > max_step) | (step < 1 / max_step))]
    return issues([("vốn hóa", "fundamentals", r.symbol, r.date, f"vốn hóa {r.cap:.3g} USD") for r in out.itertuples()]
                  + [("số cổ phiếu nhảy", "fundamentals", r.symbol, r.date, f"x{step[r.Index]:.3g}")
                     for r in jumped.itertuples()])


def missing_caps(fundamentals, membership, prices, start, max_age_days=200):
    """Cuối mỗi quý, thành viên có giá mà không có số cổ phiếu còn mới: mất E/P, B/P (cổng 80% không bắt được)."""
    shares = fundamentals[fundamentals["field"] == "shares_outstanding"]
    found = []
    for t in pd.date_range(start, prices["date"].max(), freq="QE"):
        m = membership[(membership["start_date"] <= t) & (membership["end_date"].isna() | (t < membership["end_date"]))]
        near = prices[(prices["date"] <= t) & (prices["date"] > t - pd.Timedelta(days=10))]
        have = shares[(shares["filed"] < t) & (shares["period_end"] > t - pd.Timedelta(days=max_age_days))]
        for symbol in sorted(set(m["symbol"]) & set(near["symbol"]) - set(have["symbol"])):
            found.append(("thiếu vốn hóa", "fundamentals", symbol, t, "có giá nhưng không có số cổ phiếu còn mới"))
    return issues(found)


def split_missing(missing, caps, size, margin):
    """Tách (lỗi, cảnh báo). Chỉ là cảnh báo khi số cổ phiếu cũ (dưới 400 ngày) cho vốn hóa dưới `margin` lần
    công ty thứ `size` ở cùng ngày, tức quá nhỏ để vào danh mục. Không có cả số cũ thì vẫn là lỗi."""
    bar = caps.groupby("date")["cap"].apply(lambda c: c.nlargest(size).iloc[-1] * margin if len(c) >= size else 0.0)
    known = caps.set_index(["symbol", "date"])["cap"]
    small = pd.Series([known.get((r.symbol, r.date), np.inf) < bar.get(r.date, 0.0) for r in missing.itertuples()],
                      index=missing.index, dtype=bool)
    return missing[~small], missing[small]


def lost_symbols(old, new, table, reviewed):
    """Mã có trong bảng lần trước mà bảng mới không còn (trừ mã đã kiểm trong reviewed.csv, gate `lost`)."""
    ok = set(reviewed[(reviewed["gate"] == "lost") & (reviewed["table"] == table)
                      & (reviewed["verdict"] == "that")]["symbol"])
    return sorted(set(old["symbol"]) - set(new["symbol"]) - ok)


def check_coverage(coverage, minimum):
    return issues([("độ phủ tài chính", "fundamentals", "", r["date"], f"{f}={r[f]:.0%} < {minimum:.0%}")
                   for r in coverage.to_dict("records") for f in REQUIRED if r[f] < minimum])


def run(tables, reviewed=None):
    """tables: {tên bảng: DataFrame} (kể cả holdout). Trả (lỗi còn lại, độ phủ, cảnh báo không chặn)."""
    cfg = load_config("data")
    q = cfg["quality"]
    reviewed = load_reviewed() if reviewed is None else reviewed
    found = [check_duplicates(df, name) for name, df in tables.items()]
    for name in ["stocks_prices", "stocks_benchmark", "crypto_spot", "crypto_futures", "stock_perps"]:
        if name not in tables:
            continue
        df = tables[name]
        found += [check_prices(df, name), jumps(df, name, q["max_daily_jump"])]
        if name.startswith("stocks"):
            found.append(gaps(df, name, pd.DatetimeIndex(sorted(tables["stocks_benchmark"]["date"])),
                              q["max_gap_days"]["stocks"]))
        else:
            cal = pd.date_range(df["date"].min(), df["date"].max())
            found.append(gaps(df, name, cal, q["max_gap_days"]["crypto"]))
    coverage, minor = None, issues([])
    if "fundamentals" in tables:
        from portfolio import core  # nạp ở đây vì kéo theo cvxpy, các lệnh tải lẻ không cần
        coverage = fundamental_coverage(tables["fundamentals"], tables["membership"], tables["stocks_prices"],
                                        cfg["start"]["stocks"], tables["stocks_prices"]["date"].max())
        found.append(check_coverage(coverage, q["min_fundamental_coverage"]))
        caps = market_caps(tables["fundamentals"], tables["membership"], tables["stocks_prices"], tables["splits"],
                           cfg["start"]["stocks"])
        found.append(check_market_cap(caps, *q["market_cap_usd"], q["max_share_step"]))
        missing = missing_caps(tables["fundamentals"], tables["membership"], tables["stocks_prices"], cfg["start"]["stocks"])
        missing, minor = split_missing(missing, caps, core.SIZE, q["small_cap_margin"])
        found.append(missing)
    found = [f for f in found if len(f)]
    all_issues = pd.concat(found, ignore_index=True) if found else issues([])
    return unreviewed(all_issues, reviewed), coverage, unreviewed(minor, reviewed)
