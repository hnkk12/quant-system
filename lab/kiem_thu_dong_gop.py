"""L4b tiếp: phần lãi đến từ mã nào, ngày bắt đầu, và thiếu mã rời sàn. `python -m lab.kiem_thu_dong_gop`"""
import sys

import numpy as np
import pandas as pd

from data.config import ROOT
from lab.kiem_thu import HOLDOUT, OUT, load_panel, schedule, simulate_fast, stats, top_weights

FIRST = pd.Timestamp("2011-01-03")


def daily_weights(p, rows, W, lag=1):
    """Tỷ trọng đầu mỗi phiên (sau trôi giá) của một danh mục: ma trận phiên x mã."""
    exe, out = rows + lag, np.zeros(p.adj.shape)
    for i, a in enumerate(exe):
        b = exe[i + 1] if i + 1 < len(exe) else len(p.dates) - 1
        cols = np.flatnonzero(W[i])
        value = W[i, cols] * p.adj[a:b, cols] / p.adj[a, cols]
        out[np.ix_(range(a + 1, b + 1), cols)] = value / value.sum(1, keepdims=True)
    return out


def main():
    p = load_panel()
    cap = p.cap
    rows = schedule(p.dates, 3)
    rows = rows[p.dates[rows] >= "2010-12-31"]
    s = p.dates.get_loc(FIRST)
    dates, rf = p.dates[s:], p.rf[s:]

    def curve(c, n=50, limit=0.10):
        W = np.array([top_weights(c[r], n, limit) for r in rows])
        return simulate_fast(p, rows, W[:, None], [10], 1, FIRST)[0][:, 0, 0], W

    core, W = curve(cap)
    every, WA = curve(cap, None, None)
    r = np.vstack([np.zeros(p.adj.shape[1]), p.adj[1:] / p.adj[:-1] - 1])
    r = np.nan_to_num(r)
    # đóng góp cộng dồn quy theo giá trị đầu kỳ: NAV(t-1) * w * r; tổng = NAV cuối - 1 (trước phí)
    level = pd.Series(core, dates).shift(1, fill_value=1).to_numpy()[:, None]
    mine = (daily_weights(p, rows, W)[s:] * r[s:] * level).sum(0)
    # đóng góp vào phần HƠN "mọi thành viên": chênh tỷ trọng x lãi, cộng số học, quy ra %/năm
    years = (dates[-1] - dates[0]).days / 365.25
    active = ((daily_weights(p, rows, W) - daily_weights(p, rows, WA))[s:] * r[s:]).sum(0) / years
    t = pd.DataFrame({"symbol": p.symbols, "gop_vao_lai_tong": mine, "phan_lai_tong": mine / mine.sum(),
                      "gop_hon_moi_thanh_vien_moi_nam": active, "ty_trong_tb": daily_weights(p, rows, W)[s:].mean(0)})
    t = t[t["ty_trong_tb"] > 0].sort_values("gop_vao_lai_tong", ascending=False)
    t.to_csv(OUT / "dong_gop.csv", index=False, float_format="%.6f", encoding="utf-8")
    print(t.head(12).round(4).to_string(), "\n", t.sort_values("gop_hon_moi_thanh_vien_moi_nam").iloc[np.r_[0:6, -8:0]].round(4).to_string())
    print("số mã từng có", len(t), "tổng", mine.sum(), core[-1] - 1)

    top = t["symbol"].tolist()
    out = []
    drops = {"không bỏ": [], "bỏ AAPL": ["AAPL"], "bỏ NVDA": ["NVDA"], "bỏ AAPL, NVDA": ["AAPL", "NVDA"],
             "bỏ 5 mã góp nhiều nhất": top[:5], "bỏ 10 mã góp nhiều nhất": top[:10], "bỏ 5 mã góp ít nhất": top[-5:]}
    spx = stats(p.spx[s:], dates, rf)
    for name, bad in drops.items():
        bad = [x for g in bad for x in (("GOOG", "GOOGL") if g in ("GOOG", "GOOGL") else (g,))]
        c = cap.copy()
        c[:, np.isin(p.symbols, bad)] = np.nan
        a, b = stats(curve(c)[0], dates, rf), stats(curve(c, None, None)[0], dates, rf)
        out.append({"cach": name, "ma": " ".join(bad), "loi50_cagr": a["cagr"], "loi50_sharpe": a["sharpe"], "loi50_giam_sau": a["max_drawdown"],
                    "moi_thanh_vien_cagr": b["cagr"], "moi_thanh_vien_sharpe": b["sharpe"], "sp500_cagr": spx["cagr"], "sp500_sharpe": spx["sharpe"]})
    out = pd.DataFrame(out)
    out.to_csv(OUT / "bo_ma.csv", index=False, float_format="%.6f", encoding="utf-8")
    print(out.drop(columns="ma").round(4).to_string())

    # ngày bắt đầu: vào ở mỗi cuối tháng, giữ tới 23/12/2024 và giữ đúng 1/3/5 năm
    C = pd.DataFrame({"loi50": core, "moi_thanh_vien": every, "sp500": p.spx[s:] / p.spx[s]}, dates)
    f = pd.read_csv(ROOT / "data/raw/funds/topcap.csv", index_col=0, parse_dates=True)
    f = f[f.index < HOLDOUT]
    C["XLG"], C["OEF"] = f["XLG"].reindex(dates), f["OEF"].reindex(dates)
    C.to_csv(OUT / "duong_lai.csv", float_format="%.6f", encoding="utf-8")
    ends = pd.Series(range(len(C)), C.index).groupby([C.index.year, C.index.month]).last().to_numpy()
    begin = []
    for i in np.r_[0, ends[:-1]]:
        row = {"bat_dau": C.index[i]}
        for h, name in ((None, "toi_cuoi"), (252, "1_nam"), (756, "3_nam"), (1260, "5_nam")):
            j = len(C) - 1 if h is None else i + h
            if j >= len(C) or j - i < 252:
                continue
            y = (C.index[j] - C.index[i]).days / 365.25
            g = (C.iloc[j] / C.iloc[i]) ** (1 / y) - 1
            row |= {f"loi50_{name}": g["loi50"], f"sp500_{name}": g["sp500"], f"hon_{name}": g["loi50"] - g["sp500"]}
        begin.append(row)
    begin = pd.DataFrame(begin)
    begin.to_csv(OUT / "ngay_bat_dau.csv", index=False, float_format="%.6f", encoding="utf-8")
    h = begin.filter(like="hon_")
    print(h.describe().round(4).to_string(), "\ntỷ lệ hơn", (h > 0).where(h.notna()).mean().round(3).to_dict())

    # quỹ thật (đủ mã rời sàn, đã trừ phí 0,20%/năm) từ khi có, gồm đoạn trước 2011
    rows_ = []
    for fund, a in (("XLG", "2005-05-10"), ("OEF", "2000-10-27")):
        x = f[[fund, "SPY"]].loc[a:].dropna()
        for lo, hi in ((x.index[0], pd.Timestamp("2011-01-03")), (FIRST, x.index[-1]), (x.index[0], x.index[-1])):
            z = x[lo:hi]
            y = (z.index[-1] - z.index[0]).days / 365.25
            g, q = (z.iloc[-1] / z.iloc[0]) ** (1 / y) - 1, z.pct_change().dropna()
            d = q[fund] - q["SPY"]
            rows_.append({"quy": fund, "tu": z.index[0], "den": z.index[-1], "quy_cagr": g[fund], "SPY_cagr": g["SPY"], "hon": g[fund] - g["SPY"],
                          "do_lech_bam": d.std() * 252 ** .5, "t": d.mean() / d.std() * len(d) ** .5})
    rows_ = pd.DataFrame(rows_)
    rows_.to_csv(OUT / "quy_that.csv", index=False, float_format="%.6f", encoding="utf-8")
    print(rows_.round(4).to_string())

    # thiếu mã rời sàn: theo năm, số thành viên thiếu giá / thiếu vốn hóa, và "mọi thành viên" hơn S&P 500 bao nhiêu
    m = pd.read_parquet(ROOT / "data/processed/stocks_v2/membership.parquet")
    miss = []
    for y in range(2011, 2025):
        i = p.dates.searchsorted(pd.Timestamp(f"{y}-01-01")) - 1
        d = p.dates[i]
        now = set(m.loc[(m["start_date"] <= d) & (m["end_date"].isna() | (d < m["end_date"])), "symbol"])
        z = C[C.index.year <= y].groupby(C[C.index.year <= y].index.year).last().loc[[y]] / (C[C.index.year < y].iloc[-1] if y > 2011 else 1)
        have = {q for q, ok in zip(p.symbols, np.isfinite(p.close[i])) if ok}
        gone = sorted(now - have)
        miss.append({"nam": y, "thanh_vien": len(now), "thieu_gia": len(gone), "thieu_pct": len(gone) / len(now),
                     "moi_thanh_vien_hon_sp500": float(z["moi_thanh_vien"].iloc[0] - z["sp500"].iloc[0]),
                     "loi50_hon_sp500": float(z["loi50"].iloc[0] - z["sp500"].iloc[0]), "ma_thieu": " ".join(gone)})
    miss = pd.DataFrame(miss)
    miss.to_csv(OUT / "thieu_ma.csv", index=False, float_format="%.6f", encoding="utf-8")
    print(miss.drop(columns="ma_thieu").round(4).to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
