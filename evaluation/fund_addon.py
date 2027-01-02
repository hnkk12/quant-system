"""Phép thử J: thêm quỹ xu hướng (T) hoặc quỹ chia đều rủi ro (R) vào 60/40. Chạy: python -m evaluation.fund_addon"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

END = pd.Timestamp("2024-12-24")
BASKETS = {"T": ["RYMFX", "AQMIX", "AMFAX", "ABYIX", "PQTIX", "EBSIX", "LFMIX", "DBMF", "KMLM"],
           "R": ["AQRIX", "ABRYX", "RPAR"]}
SEGMENTS = [("", "2015"), ("2016", "2019"), ("2020", "2024")]
DATA = Path(os.environ.get("QF_DATA_DIR", "data"))


def download():
    path = DATA / "raw" / "funds" / "prices.csv"
    if not path.exists():
        import yfinance as yf
        yf.set_tz_cache_location(str(Path(".cache/yfinance").resolve()))
        names = sum(BASKETS.values(), [])
        out = yf.download(names, start="2006-01-01", end=str(END.date()), auto_adjust=False, progress=False)["Adj Close"]
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(path)
    return pd.read_csv(path, index_col=0, parse_dates=True).dropna(axis=1, how="all")


def mix(returns, target, cost=0.0005):
    """target(ngày) -> Series tỷ trọng; cân ở close cuối quý, áp dụng từ phiên sau."""
    held, out = target(returns.index[0]), {}
    quarter = returns.index.to_period("Q")
    for i in range(1, len(returns)):
        r = returns.iloc[i].reindex(held.index).fillna(0.0)
        g = float((held * r).sum())
        held = held * (1 + r) / (1 + g)
        if i + 1 < len(returns) and quarter[i + 1] != quarter[i]:
            new = target(returns.index[i])
            both = new.index.union(held.index)
            g -= cost * float((new.reindex(both, fill_value=0) - held.reindex(both, fill_value=0)).abs().sum())
            held = new
        out[returns.index[i]] = g
    return pd.Series(out)


def basket(returns, names):
    names = [n for n in names if n in returns]
    seen = returns[names].notna().cumsum()

    def target(date):
        live = [n for n in names if seen.at[date, n] >= 60 and returns[n].loc[:date].tail(5).notna().any()]
        return pd.Series(1 / len(live), index=live)
    first = seen.max(axis=1).ge(60).idxmax()
    return mix(returns.loc[first:], target)


def stats(x, rf):
    e, q = x - rf.reindex(x.index), (1 + x).cumprod()
    return {"sharpe": e.mean() / e.std() * 252 ** .5, "lai": q.iloc[-1] ** (252 / len(q)) - 1,
            "sau": (1 - q / q.cummax()).max()}


def main():
    funds = download()
    core = pd.read_parquet(DATA / "processed/multi/prices.parquet", columns=["date", "symbol", "adj_close"])
    core = core[core["symbol"].isin(["SPY", "IEF"]) & (core["date"] < END)]
    core = core.pivot(index="date", columns="symbol", values="adj_close").loc["2006":]
    returns = core.join(funds[funds.index < END]).pct_change(fill_method=None).iloc[1:]
    macro = pd.read_parquet(DATA / "processed/multi/macro.parquet")
    rf = macro[macro["series"] == "DGS3MO"].dropna(subset=["value"]).set_index("date")["value"].sort_index()
    rf = (rf / 100 / 252).reindex(returns.index, method="ffill")
    print("có giá từ:", {c: str(returns[c].first_valid_index().date()) for c in funds.columns})
    print("thiếu:", [n for n in sum(BASKETS.values(), []) if n not in funds])
    for code, names in BASKETS.items():
        extra = basket(returns, names)
        base = returns.loc[extra.index[0]:, ["SPY", "IEF"]]
        bench = mix(base, lambda d: pd.Series({"SPY": .6, "IEF": .4}))
        extra = extra.reindex(bench.index).fillna(0)
        dropped = {n: basket(returns, [m for m in names if m != n]) for n in names if n in returns}
        s = stats(extra, rf)
        print(f"\nRổ {code} riêng: Sharpe {s['sharpe']:.2f} lãi {s['lai']:.1%} sâu {s['sau']:.1%} "
              f"tương quan 60/40 {extra.corr(bench):.2f} | "
              + " ".join(f"{y}: {(1 + extra[str(y)]).prod() - 1:.0%}" for y in (2008, 2011, 2018, 2020, 2022, 2023, 2024) if (extra.index.year == y).any()))

        def blend(sleeve, w):
            x = base.assign(X=sleeve).loc[sleeve.index[0]:]
            return mix(x, lambda d: pd.Series({"SPY": .6 * (1 - w), "IEF": .4 * (1 - w), "X": w}))
        for w in (.1, .2):
            x = blend(extra, w)
            b = bench.reindex(x.index)
            a, m = stats(x, rf), stats(b, rf)
            print(f"[{code} {w:.0%}] Sharpe {a['sharpe']:.2f}/{m['sharpe']:.2f} lãi {a['lai']:.1%}/{m['lai']:.1%} sâu {a['sau']:.1%}/{m['sau']:.1%}")
            seg = [(stats(x[p or None:q], rf)["sharpe"], stats(b[p or None:q], rf)["sharpe"]) for p, q in SEGMENTS]
            print("   ba đoạn:", " | ".join(f"{u:.2f}/{v:.2f}" for u, v in seg))
            e, f = x - rf.reindex(x.index), b - rf.reindex(b.index)
            roll = (e.rolling(756).mean() / e.rolling(756).std() - f.rolling(756).mean() / f.rolling(756).std()).dropna()
            gain = (x - b).groupby(x.index.year).sum()
            keep = x.index.year != gain.idxmax()
            year = stats(x[keep], rf)["sharpe"] - stats(b[keep], rf)["sharpe"]
            out = {}
            for n, z in dropped.items():
                v = blend(z, w)
                out[n] = stats(v, rf)["sharpe"] - stats(bench.reindex(v.index).dropna(), rf)["sharpe"]
            g, pair, n = np.random.default_rng(1), np.c_[e, f], len(e)
            diffs = []
            for _ in range(2000):
                k = (g.integers(0, n - 126, n // 126 + 1)[:, None] + np.arange(126)).ravel()[:n]
                z = pair[k]
                o = z.mean(0) / z.std(0) * 252 ** .5
                diffs.append(o[0] - o[1])
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            passed = all(u > v for u, v in seg) and a["sau"] <= m["sau"] and (roll > 0).mean() >= .65 and year > 0 and min(out.values()) > 0
            print(f"   cửa sổ 3 năm hơn mốc {(roll > 0).mean():.0%}; bỏ năm {gain.idxmax()}: {year:+.3f}; bỏ từng quỹ tệ nhất {min(out, key=out.get)} "
                  f"{min(out.values()):+.3f}; chênh 95% {lo:+.2f}..{hi:+.2f}; ĐẠT={passed}")


if __name__ == "__main__":
    main()
