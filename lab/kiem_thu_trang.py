"""L4e: soát trang Mua gì và dữ liệu vốn hóa từ bảng gốc, không dùng report/decision.py hay report/invest.py. `python -m lab.kiem_thu_trang`

Giá sau 24/12/2024 chỉ dùng cho rủi ro của danh mục hiện tại (như trang), không tính hiệu suất chiến lược nào.
"""
import json
import re
import sys

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from data.config import ROOT
from lab.kiem_thu import OUT, V2, capped, load_panel, schedule, simulate_fast, stats, top_weights

D = ROOT / "data" / "processed" / "stocks"
STALE = 200


def har(close):
    v = (close.dropna().pct_change() ** 2).to_numpy()
    c, n = np.r_[0, np.nancumsum(v)], len(v)
    m = lambda i, k: (c[i + 1] - c[i + 1 - k]) / k
    i = np.arange(22, n - 22)
    if len(i) < 750:
        return np.nan
    X = np.c_[np.ones(len(i)), v[i], m(i, 5), m(i, 22)]
    coef = np.linalg.lstsq(X, m(i + 22, 22), rcond=None)[0]
    return max(np.dot([1, v[-1], m(n - 1, 5), m(n - 1, 22)], coef), 1e-6) ** .5 * 252 ** .5


def page():
    html = (ROOT / "report" / "phan_bo.html").read_text(encoding="utf-8")
    t = pd.DataFrame(json.loads(re.search(r"id='data'>(.*?)</script>", html, re.S).group(1))).set_index("s")
    plan = html[html.index("id='plan'"):].split("</table>")[0]
    vol = re.findall(r"<td><b>(.*?)</b>.*?</td><td class='w'>.*?</td><td>.*?</td><td>.*?</td><td>(\d+)%</td><td>(.*?)</td>", plan)
    return t, {s: (int(v) / 100, n) for s, v, n in vol}, dict(re.findall(r"<span>(Beta so S&amp;P 500|Dao động dự báo)</span><b>(.*?)</b>", html))


def audit():
    f, sp, mem = (pd.read_parquet(D / f"{n}.parquet") for n in ("fundamentals", "splits", "membership"))
    prices = pd.read_parquet(D / "prices.parquet", columns=["date", "symbol", "close", "adj_close"])
    last = prices["date"].max()
    now = set(mem.loc[(mem["start_date"] <= last) & (mem["end_date"].isna() | (last < mem["end_date"])), "symbol"])
    prices = prices[prices["symbol"].isin(now)]
    C, A = (prices.pivot(index="date", columns="symbol", values=c) for c in ("close", "adj_close"))
    f = f[(f["filed"] < last) & f["symbol"].isin(now)].sort_values("period_end")
    issuer = pd.read_parquet(D / "issuers.parquet").drop_duplicates("symbol").set_index("symbol")["issuer"]
    s = f[f["field"] == "shares_outstanding"].groupby("symbol").tail(1).set_index("symbol")
    factor = pd.Series({x: sp.loc[(sp["symbol"] == x) & (sp["date"] > e), "ratio"].prod() for x, e in s["period_end"].items()})
    t = pd.DataFrame({"close": C.iloc[-1], "cap": C.iloc[-1] * s["value"] * factor, "tuoi_so_cp": (last - s["period_end"]).dt.days}).reindex(sorted(now))
    old = t[(t["tuoi_so_cp"] > STALE) | t["cap"].isna()].sort_values("cap", ascending=False)
    use = t.drop(old.index).sort_values("cap", ascending=False)
    use = use[~issuer.reindex(use.index).duplicated()]
    w = pd.Series(capped(use["cap"].head(50), .10), use.index[:50])
    border = use["cap"].iloc[49]
    old.assign(so_voi_ma_thu_50=old["cap"] / border).to_csv(OUT / "thieu_von_hoa.csv", float_format="%.4g", encoding="utf-8")
    log = pd.read_csv(ROOT / "data/processed/decision/log.csv")
    log = log[log["date"] == f"{last:%Y-%m-%d}"].set_index("symbol")["weight"]
    screen, plan, tiles = page()
    bench = pd.read_parquet(D / "benchmark.parquet").set_index("date")["adj_close"]
    R, rb = A[w.index].pct_change(fill_method=None), bench.pct_change()

    def four(x, field, at, skip=0):
        g = f[(f["symbol"] == x) & (f["field"] == field) & (f["filed"] < at)]
        g = g.iloc[max(0, len(g) - 4 - skip):len(g) - skip]
        if len(g) < 4 or not 240 <= (g["period_end"].iloc[-1] - g["period_end"].iloc[0]).days <= 300 or (not skip and (at - g["period_end"].iloc[-1]).days > STALE):
            return np.nan
        return g["value"].sum()

    ago = C.index[C.index.searchsorted(last - pd.DateOffset(years=1), side="right") - 1]
    rows = []
    for x in w.index:
        r, b = R[x].iloc[-252:], rb.reindex(R.index[-252:])
        ok = r.notna() & b.notna()
        ni, rev, rev0, rev1, rev2, oi, oi1, cfo, cx = (four(x, *a) for a in (
            ("net_income", last), ("revenue", last), ("revenue", last, 4), ("revenue", ago), ("revenue", ago, 4), ("operating_income", last),
            ("operating_income", ago), ("cfo", last), ("capex", last)))
        known = lambda *v: all(map(pd.notna, v))
        half = A[x][A.index > last - pd.DateOffset(months=6)]
        vol, dd = r.std() * 252 ** .5, 1 - (half / half.cummax()).min()
        ma = C[x].iloc[-1] / C[x].iloc[-200:].mean() - 1
        pe = use["cap"][x] / ni if ni > 0 else np.nan
        gates = [ni > 0 if known(ni) else None, rev / rev0 > 1.1 and rev1 > rev2 if known(rev, rev0, rev1, rev2) else None,
                 oi / rev > oi1 / rev1 and cfo > cx if known(oi, oi1, rev, rev1, cfo, cx) else None, pe < 40 if known(pe) else None,
                 ma > 0, not (vol > .4 or dd > .25 or ni < 0)]
        rows.append({"symbol": x, "von_hoa_ty": use["cap"][x] / 1e9, "ty_trong": w[x], "ty_trong_trang": log.get(x), "har": har(A[x]), "har_trang": plan[x][0],
                     "beta": np.cov(r[ok], b[ok])[0, 1] / b[ok].var(), "phep_kiem": f"{sum(bool(g) for g in gates if g is not None)}/{sum(g is not None for g in gates)}",
                     "phep_kiem_trang": plan[x][1], "pe": pe, "pe_trang": screen["pe"][x], "doanh_thu_tang": rev / rev0 - 1, "doanh_thu_tang_trang": screen["growth"][x]})
    q = pd.DataFrame(rows).set_index("symbol")
    q.to_csv(OUT / "trang_mua_gi.csv", float_format="%.5f", encoding="utf-8")
    print(f"lệch tỷ trọng lớn nhất {(q['ty_trong'] - q['ty_trong_trang']).abs().max():.1e}; lệch HAR {(q['har'] - q['har_trang']).abs().max():.4f}; "
          f"phép kiểm khác: {q.index[q['phep_kiem'] != q['phep_kiem_trang']].tolist()}; beta {(q['beta'] * w).sum():.3f}; trang {tiles}")
    print("thiếu hoặc cũ:", len(old), "| lớn nhất", old["cap"].head(4).div(1e9).round(0).to_dict(), "| mã thứ 50", use.index[49], round(border / 1e9))

    Z = R.iloc[-252:].apply(lambda r: r.fillna(r.mean()), axis=1)
    cov = LedoitWolf().fit(Z).covariance_
    scale = q["har"].to_numpy() / np.sqrt(np.diag(cov))
    whole = (R.iloc[-1250:].fillna(0) @ w)
    print("dao động: HAR trên chuỗi", round(har((1 + whole).cumprod()), 4), "| ma trận với HAR từng mã", round(float(np.sqrt(w @ (cov * np.outer(scale, scale)) @ w)), 4),
          "| thực 252 phiên", round(whole.iloc[-252:].std() * 252 ** .5, 4), "| thực 22 phiên", round(whole.iloc[-22:].std() * 252 ** .5, 4))
    # danh mục hôm nay qua các đợt sập, gồm 2008 mà trang không có
    B = pd.read_parquet(V2 / "prices.parquet", columns=["date", "symbol", "adj_close"], filters=[("symbol", "in", list(w.index))]).pivot(index="date", columns="symbol", values="adj_close")
    spx = pd.read_parquet(V2 / "benchmark.parquet").set_index("date")["close"]
    out = []
    for name, a, z in (("2008", "2007-10-09", "2009-03-09"), ("2018", "2018-09-20", "2018-12-24"), ("2020", "2020-02-19", "2020-03-23"), ("2022", "2022-01-03", "2022-10-12")):
        base, m = B.loc[a], spx.loc[a:z] / spx.loc[a]
        have = base.notna().reindex(w.index)
        part = (B.loc[a:z, w.index[have]].ffill() / base[w.index[have]]) @ w[have]
        dd = lambda v: (v / v.cummax() - 1).min()
        out.append({"dot": name, "vang_mat_ty_trong": w[~have].sum(), "giam_sau_vang_la_tien_mat": dd(part + w[~have].sum()),
                    "giam_sau_vang_theo_sp500": dd(part + w[~have].sum() * m), "sp500": dd(m), "vang": " ".join(w.index[~have])})
    out = pd.DataFrame(out)
    out.to_csv(OUT / "stress.csv", index=False, float_format="%.4f", encoding="utf-8")
    print(out.drop(columns="vang").round(3).to_string())


def history():
    """Lỗi số cổ phiếu trong lịch sử ở mã từng vào top 60, và ảnh hưởng tới lõi 50."""
    p = load_panel()
    cap = p.cap
    at = {s: i for i, s in enumerate(p.symbols)}
    rank = pd.DataFrame(cap).rank(axis=1, ascending=False).to_numpy()
    rows = []
    for j, s in enumerate(p.symbols):
        x = pd.Series(np.where(np.isfinite(cap[:, j]), p.shares[:, j], np.nan)).dropna()
        c = x / x.shift()
        for i in c.index[(c > 1.3) | (c < .77)]:
            if np.nan_to_num(rank[max(0, i - 60):i + 60, j], nan=999).min() <= 60:
                rows.append({"symbol": s, "ngay": p.dates[i], "so_cp_nhan": c[i], "von_hoa_ty": cap[i, j] / 1e9})
    pd.DataFrame(rows).to_csv(OUT / "nhay_so_co_phieu.csv", index=False, float_format="%.3f", encoding="utf-8")
    rows = schedule(p.dates, 3)
    rows = rows[p.dates[rows] >= "2010-12-31"]
    run = lambda c: (W := np.array([[top_weights(c[r], 50, .10)] for r in rows]), stats(*(lambda n, d: (n[:, 0, 0], d, p.rf[-len(d):]))(*simulate_fast(p, rows, W, [10], 1, "2011-01-03"))))
    w0, s0 = run(cap)
    out = [{"loi": "như dữ liệu đang có", "cagr": s0["cagr"], "sharpe": s0["sharpe"]}]
    for name, day, s, k in (("Alphabet gấp đôi 30/06/2014", "2014-06-30", "GOOGL", .5), ("WFC còn một nửa 29/09/2023", "2023-09-29", "WFC", 2.0),
                            ("Alphabet vắng cả quý 1/2016 (như N7)", "2015-12-31", "GOOGL", np.nan)):
        c, r = cap.copy(), p.dates.get_loc(day)
        if np.isnan(k):
            c[r, [at["GOOG"], at["GOOGL"]]] = np.nan
        else:
            c[r, at[s]] *= k
        w1, s1 = run(c)
        i = list(rows).index(r)
        out.append({"loi": name, "cagr": s1["cagr"], "sharpe": s1["sharpe"], "ty_trong_cu": w0[i, 0, at[s]], "ty_trong_khi_doi": w1[i, 0, at[s]]})
    out = pd.DataFrame(out)
    out.to_csv(OUT / "anh_huong_loi.csv", index=False, float_format="%.6f", encoding="utf-8")
    print(out.round(5).to_string())


def match():
    """L4a: chênh giữa bản độc lập và đường N7 bản c đã lưu, trên đúng khoảng ngày của N7."""
    p = load_panel()
    cap, rows = p.cap, schedule(p.dates, 3)
    r7 = pd.read_csv(ROOT / "report/methods_N7_curves.csv", index_col=0, parse_dates=True)
    rows = rows[(p.dates[rows] >= "2011-03-31") & (p.dates[rows] <= "2024-06-30")]
    nav, dates, _, exe = simulate_fast(p, rows, np.array([[top_weights(cap[r], 50, .10)] for r in rows]), [10], 1, detail=True)
    mine = pd.Series(nav[:, 0, 0], dates).pct_change().reindex(r7.index)
    mine.iloc[0] -= 0.001  # phí lần mua đầu
    t = pd.DataFrame({"kiem_thu": mine, "N7_c": r7["c"], "sp500": r7["sp500"]})
    t.to_csv(OUT / "l4a.csv", float_format="%.6f", encoding="utf-8")
    y = (t.index[-1] - t.index[0]).days / 365.25
    print("L4a", t.index[0].date(), t.index[-1].date(), ((1 + t).prod() ** (1 / y) - 1).round(5).to_dict(), "tương quan", round(t["kiem_thu"].corr(t["N7_c"]), 6))


def trials():
    g = pd.concat([pd.read_csv(OUT / f"{n}.csv", encoding="utf-8").assign(nguon=n) for n in ("grid", "offset")])
    out = pd.DataFrame({"name": "L4b-" + g["nguon"], "config": g["so_ma"].astype(str) + "ma/tran" + g["tran"].astype(str) + "/" + g["chu_ky"] + "/tre" + g["tre"].astype(str)
                        + "/phi" + g["phi_bps"].astype(str) + "/lech" + g["lech"].astype(str), "window": "2011-01-03..2024-12-23", "sharpe": g["sharpe"], "cagr": g["cagr"],
                        "max_drawdown": g["max_drawdown"], "ghi_chu": "bản đồ độ nhạy, không dùng để chọn"})
    b = pd.read_csv(OUT / "bo_ma.csv", encoding="utf-8")
    out = pd.concat([out, pd.DataFrame({"name": "L4b-bo-ma", "config": b["cach"], "window": "2011-01-03..2024-12-23", "sharpe": b["loi50_sharpe"], "cagr": b["loi50_cagr"],
                                        "max_drawdown": b["loi50_giam_sau"], "ghi_chu": "bỏ mã sau khi đã biết kết quả"})])
    out.drop_duplicates("config").to_csv(OUT / "trials.csv", index=False, float_format="%.6f", encoding="utf-8")
    print("trials", out["config"].nunique())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for job in (match, audit, history, trials):
        job()
