"""Số đo từng mã S&P 500 và bộ lọc tăng trưởng; dùng chung cho trang Mua gì và phép thử quá khứ. Không có điểm dự đoán."""
import numpy as np
import pandas as pd

from data import io
from data.config import load_config
from features.fundamental import fundamental_features

STOCK_CAP = 0.05         # giả định: trần một mã tự chọn
MIN_GROWTH, MAX_PE = 0.10, 40  # bộ lọc tăng trưởng, chốt trước khi thử (D39)
MONTH_SWING = 0.01       # giả định: một tháng bình thường, một mã làm tổng vốn dao động tối đa 1%


def odd_revenue(fundamentals, last):
    """Mã có quý doanh thu nhảy hẳn (trên 2,5 lần hoặc dưới 0,4 lần) so với cả mức giữa 2 năm lẫn quý liền trước.

    Tăng đều nhiều quý liền (như MU 2026) là tăng thật, không phải hồ sơ sai.
    """
    f = fundamentals[(fundamentals["field"] == "revenue") & (fundamentals["filed"] <= last)
                     & (fundamentals["period_end"] > last - pd.DateOffset(months=27))]
    f = f.sort_values(["period_end", "filed"]).drop_duplicates(["symbol", "period_end"], keep="last")
    ratio = f["value"] / f.groupby("symbol")["value"].transform("median")
    step = (f["value"] / f.groupby("symbol")["value"].shift()).fillna(1)  # quý đầu cửa sổ chưa có quý trước để so
    return set(f.loc[~ratio.between(0.4, 2.5) & ~step.between(0.4, 2.5), "symbol"])


def measure(now, ago, adj, close, members, odd, sectors=None):
    """Mọi số đo của từng mã tại dòng cuối của `adj`, `close`; dùng chung cho trang web và cho phép thử quá khứ.

    now, ago: bảng fundamental_features (index là mã) hôm nay và một năm trước.
    """
    last, flags = adj.index[-1], load_config("risk")["alerts"]["flags"]
    recent = close[close.index >= last - pd.Timedelta(days=7)].notna().any()
    names = sorted(s for s in members if recent.get(s, False))
    adj, close = adj[names].ffill(), close[names]
    year, half = adj.iloc[-253:], adj[adj.index > last - pd.DateOffset(months=6)]
    now, ago = now.reindex(names), ago.reindex(names)
    strange = pd.Series([s in odd for s in names], names)
    ep, growth = now["ep"].mask(strange), now["rev_growth"].mask(strange)
    t = pd.DataFrame({
        "sector": "" if sectors is None else sectors.reindex(names).fillna(""), "close": close.ffill().iloc[-1],
        "vol": (year.pct_change(fill_method=None).std() * 252 ** 0.5).where(adj.notna().sum() >= 200),
        "dd6": 1 - (half / half.cummax()).min(),
        "ret12": adj.iloc[-1] / adj[adj.index <= last - pd.DateOffset(years=1)].iloc[-1] - 1,
        "ma": (close.ffill().iloc[-1] / close.iloc[-200:].mean() - 1).where(close.iloc[-200:].notna().sum() >= 190),
        "ep": ep, "pe": (1 / ep).where(ep > 0), "loss": ep < 0, "growth": growth, "growth_before": ago["rev_growth"],
        "margin": now["op_margin"], "margin_up": now["op_margin"] - ago["op_margin"], "fcf": now["fcf_margin"],
        "cap": now["market_cap"]}, index=names)
    checks = {"biến động cao": t["vol"] > flags["volatility"]["stocks"],
              "giảm sâu": t["dd6"] > flags["drawdown_6m"]["stocks"], "lợi nhuận âm": ep < 0, "số liệu lạ": strange}
    t["flags"] = [[k for k, v in checks.items() if v[s]] for s in names]
    # từng cửa của bộ lọc tăng trưởng (D39), theo đúng thứ tự hiện trên trang
    t["g_profit"] = ep > 0
    t["g_growth"] = (growth > MIN_GROWTH) & (t["growth_before"] > 0)
    t["g_quality"] = (t["margin_up"] > 0) & (t["fcf"] > 0)
    t["g_price"] = t["pe"] < MAX_PE
    t["g_trend"] = t["ma"] > 0
    t["g_risk"] = [not f for f in t["flags"]]
    t["ok"] = t[GATES].all(axis=1)
    return t


GATES = ["g_profit", "g_growth", "g_quality", "g_price", "g_trend", "g_risk"]


def passing(*args):
    t = measure(*args)
    return t.index[t["ok"]].tolist()


def screen():
    """(bảng số đo mọi mã đang trong S&P 500, ngày dữ liệu)."""
    prices = io.load_prices("stocks", include_holdout=True)
    last = prices["date"].max()
    members = set(io.members_on(last)["symbol"])
    prices = prices[prices["symbol"].isin(members)]
    filed = io.read_table("fundamentals", include_holdout=True)
    f = fundamental_features(filed, prices[prices["date"] > last - pd.DateOffset(days=380)], io.load_splits(),
                             [last - pd.DateOffset(years=1), last])
    ago, now = (f[f["date"] == d].set_index("symbol") for d in sorted(f["date"].unique()))
    adj, close = (prices.pivot(index="date", columns="symbol", values=c) for c in ("adj_close", "close"))
    sectors = io.load_membership().sort_values("start_date").groupby("symbol")["sector"].last()
    out = measure(now, ago, adj, close, members, odd_revenue(filed, last), sectors)
    out["worst"] = 1 - (adj[out.index] / adj[out.index].cummax()).min()
    out["since"] = [int(adj[s].first_valid_index().year) for s in out.index]
    out["pe_mid"] = out.groupby("sector")["pe"].transform("median")
    out["most"] = most(out["vol"], out["loss"])
    return out.rename_axis("s").reset_index().assign(grow=out["ok"].to_numpy()), last


def most(vol, loss):
    """Trần tỷ trọng một mã: dao động tháng thường gặp không quá MONTH_SWING tổng vốn; công ty lỗ hoặc thiếu số: 0."""
    cap = (MONTH_SWING / (vol / 12 ** 0.5)).clip(upper=STOCK_CAP)
    return cap.where(~loss.astype(bool), 0.0).fillna(0.0)
