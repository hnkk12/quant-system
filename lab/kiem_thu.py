"""Bộ mô phỏng độc lập của phần kiểm thử (L4). KHÔNG import evaluation/methods.py hay portfolio/core.py.

Quy ước thời gian: tín hiệu ở close phiên t (chỉ dùng hồ sơ filed < t), mua ở close phiên t+trễ (mặc định 1),
lãi tính từ phiên t+trễ+1. Mã ngừng có giá giữa kỳ thì giữ giá cuối tới lần cân sau (coi như tiền mặt lãi 0).

Dùng lại cho đợt 2:
    p = load_panel()
    simulate_slow(p, {ngày_tín_hiệu: Series tỷ trọng}, bps=10, lag=1)  # sổ lệnh từng ngày, dễ soi
    simulate_fast(p, rows, W, bps=[...], lag=1)                        # nhiều danh mục cùng lịch, nhanh
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from data.config import ROOT

V2 = ROOT / "data" / "processed" / "stocks_v2"
OUT = ROOT / "report" / "lab" / "kiem-thu"
HOLDOUT = pd.Timestamp("2024-12-24")  # không tính hiệu suất từ ngày này
START, END = pd.Timestamp("2010-12-31"), pd.Timestamp("2024-12-23")
YEAR = 252


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    symbols: np.ndarray
    close: np.ndarray   # đã chỉnh chia tách, NaN khi không có giá
    adj: np.ndarray     # chỉnh cả cổ tức, kéo giá cuối sau khi ngừng giao dịch
    shares: np.ndarray  # số cổ phiếu biết được tại phiên đó, quy về cùng thang chia tách với close
    age: np.ndarray     # tuổi (ngày) của số cổ phiếu
    member: np.ndarray
    issuer: np.ndarray
    sector: np.ndarray
    spx: np.ndarray     # S&P 500 tính cả cổ tức
    rf: np.ndarray      # lãi phi rủi ro theo phiên

    @property
    def cap(self):
        """Vốn hóa của mã đủ điều kiện (thành viên, có giá, có số cổ phiếu); mỗi công ty một mã."""
        cap = np.where(self.member & np.isfinite(self.close), self.close * self.shares, np.nan)
        cap[~(cap > 0)] = np.nan
        for issuer in pd.Series(self.issuer).value_counts().loc[lambda x: x > 1].index:
            cols = np.flatnonzero(self.issuer == issuer)
            block = np.nan_to_num(cap[:, cols], nan=-1)
            keep = block.argmax(1)
            for j, c in enumerate(cols):
                cap[keep != j, c] = np.nan
        return cap


def shares_asof(filings, splits, days):
    """Số cổ phiếu biết tại mỗi ngày trong `days` cho một mã: hồ sơ có filed < ngày, kỳ mới nhất.

    filings: period_end, filed, value (số gốc). Giá close đã chỉnh mọi lần chia tách về sau, nên nhân số gốc
    với tích các tỷ lệ chia tách xảy ra SAU period_end."""
    value, age = np.full(len(days), np.nan), np.full(len(days), np.nan)
    best = pd.Timestamp.min
    for end, filed, v in filings.sort_values(["filed", "period_end"])[["period_end", "filed", "value"]].itertuples(index=False):
        if end < best or not v > 0:
            continue  # hồ sơ nộp muộn cho kỳ cũ không đè lên số mới hơn
        best = end
        i = days.searchsorted(filed, side="right")  # phiên đầu tiên SAU ngày nộp
        value[i:] = v * splits.loc[splits["date"] > end, "ratio"].prod()
        age[i:] = (days[i:] - end).days
    return value, age


def load_panel(start="2009-06-30", folder=V2, max_date=END):
    if pd.Timestamp(max_date) >= HOLDOUT:
        raise ValueError("Panel tính hiệu suất phải dừng trước holdout")
    span = [("date", ">=", pd.Timestamp(start)), ("date", "<=", pd.Timestamp(max_date))]
    prices = pd.read_parquet(folder / "prices.parquet", columns=["date", "symbol", "close", "adj_close"], filters=span)
    bench = pd.read_parquet(folder / "benchmark.parquet", filters=span).set_index("date")["close"]
    days = pd.DatetimeIndex(bench.index)
    member = pd.read_parquet(folder / "membership.parquet")
    symbols = np.array(sorted(set(prices["symbol"]) & set(member["symbol"])))
    close = prices.pivot(index="date", columns="symbol", values="close").reindex(index=days, columns=symbols)
    adj = prices.pivot(index="date", columns="symbol", values="adj_close").reindex(index=days, columns=symbols).ffill()
    mask = np.zeros(close.shape, bool)
    at = {s: i for i, s in enumerate(symbols)}
    sector = np.array([""] * len(symbols), dtype=object)
    for s, a, b, sec in member[["symbol", "start_date", "end_date", "sector"]].itertuples(index=False):
        if s in at:
            mask[(days >= a) & ((days < b) if pd.notna(b) else True), at[s]] = True
            sector[at[s]] = sec
    facts = pd.read_parquet(folder / "fundamentals.parquet", filters=[("field", "==", "shares_outstanding")])
    facts = dict(tuple(facts.groupby("symbol")))
    splits = pd.read_parquet(folder / "splits.parquet")
    by_symbol = dict(tuple(splits.groupby("symbol")))
    shares, age = np.full(close.shape, np.nan), np.full(close.shape, np.nan)
    for s, j in at.items():
        if s in facts:
            shares[:, j], age[:, j] = shares_asof(facts[s], by_symbol.get(s, splits.iloc[:0]), days)
    issuers = pd.read_parquet(folder / "issuers.parquet").drop_duplicates("symbol").set_index("symbol")["issuer"]
    issuer = issuers.reindex(symbols).fillna(pd.Series(-np.arange(1, len(symbols) + 1), index=symbols)).to_numpy()
    factors = pd.read_parquet(ROOT / "data/processed/reference/factors.parquet")
    rf = factors.set_index("date")["rf"].reindex(days).ffill().fillna(0).to_numpy()
    return Panel(days, symbols, close.to_numpy(), adj.to_numpy(), shares, age, mask, issuer, sector, bench.to_numpy(), rf)


def capped(weights, limit):
    """Chuẩn hóa về tổng 1, cắt ở `limit`, chia phần thừa cho mã còn dưới trần theo tỷ lệ.
    Trần không khả thi (n * limit < 1) thì thành chia đều."""
    w = np.asarray(weights, float) / np.sum(weights)
    if limit is None:
        return w
    if len(w) * limit <= 1:
        return np.full(len(w), 1 / len(w))
    fixed = np.zeros(len(w), bool)
    while (w > limit + 1e-12).any():
        fixed |= w > limit + 1e-12
        w[fixed] = limit
        w[~fixed] *= (1 - limit * fixed.sum()) / w[~fixed].sum()
    return w


def top_weights(cap_row, n, limit):
    """Tỷ trọng (đủ mọi cột) của `n` công ty lớn nhất; n=None là tất cả."""
    out = np.zeros(len(cap_row))
    ok = np.flatnonzero(np.isfinite(cap_row))
    pick = ok[np.argsort(-cap_row[ok], kind="stable")][:n]
    out[pick] = capped(cap_row[pick], limit)
    return out


def schedule(days, months, offset=0, start=None):
    """Chỉ số phiên tín hiệu: phiên cuối mỗi `months` tháng (tháng chia hết), dời thêm `offset` phiên."""
    s = pd.Series(np.arange(len(days)), index=days)
    ends = s.groupby([days.year, days.month]).last()
    last = len(days) - 1
    # tháng cuối của dữ liệu chưa hết thì không phải cuối tháng
    rows = [i for (y, m), i in ends.items() if m % months == 0 and i != last]
    rows = np.array(rows) + offset
    return rows[rows < last]


def simulate_fast(p, rows, W, bps=(10,), lag=1, first=None, detail=False):
    """rows: phiên tín hiệu; W: (số kỳ, số danh mục, số mã). Trả NAV (phiên, danh mục, mức phí), từ `first`=1.

    Tiền chưa đầu tư lãi 0. Phí = bps * tổng |mua + bán| / giá trị, trừ ngay lúc khớp."""
    W, rows, bps = np.asarray(W), np.asarray(rows), np.asarray(bps, float) / 1e4
    T, K = len(p.dates), W.shape[1]
    exe = rows + lag
    keep = exe < T - 1
    exe, W = exe[keep], W[keep]
    gross = np.ones((T, K))
    cost = np.ones((T, K, len(bps)))
    held, value, turns = np.zeros((K, W.shape[2])), np.ones(K), []
    adj = p.adj
    for i, a in enumerate(exe):
        b = exe[i + 1] if i + 1 < len(exe) else T - 1
        turn = np.abs(W[i] - held).sum(1)
        turns.append(turn)
        cost[a:] *= (1 - turn[:, None] * bps)[None]
        cols = np.flatnonzero(W[i].any(0))
        rel = adj[a:b + 1, cols] / adj[a, cols]
        w = W[i][:, cols]
        path = rel @ w.T + (1 - w.sum(1))
        gross[a:b + 1] = value * path
        value = gross[b]
        held = np.zeros_like(held)
        held[:, cols] = w * rel[-1] / path[-1][:, None]
    nav = gross[:, :, None] * cost
    s = p.dates.get_loc(pd.Timestamp(first)) if first is not None else exe[0]
    nav = nav[s:] / nav[s]
    return (nav, p.dates[s:], np.array(turns), p.dates[exe]) if detail else (nav, p.dates[s:])


def simulate_slow(p, targets, bps=10, lag=1, cash_rate=False):
    """Bản chậm, giữ sổ số cổ phiếu từng ngày. targets: {ngày tín hiệu: Series tỷ trọng theo mã}. Trả Series NAV."""
    at = {s: i for i, s in enumerate(p.symbols)}
    orders = {}
    for day, w in targets.items():
        i = p.dates.searchsorted(pd.Timestamp(day), side="right") - 1 + lag
        if i < len(p.dates) - 1:
            orders[i] = w
    begin = min(orders)
    cash, units, out = 1.0, {}, {}
    for i in range(begin, len(p.dates)):
        if cash_rate and i > begin:
            cash *= 1 + p.rf[i]
        price = p.adj[i]
        value = cash + sum(q * price[at[s]] for s, q in units.items())
        if i in orders:
            goal = {s: x * value for s, x in orders[i].items() if x != 0}
            now = {s: q * price[at[s]] for s, q in units.items()}
            fee = bps / 1e4 * sum(abs(goal.get(s, 0) - now.get(s, 0)) for s in {*goal, *now})
            scale = (value - fee) / value
            units = {s: v * scale / price[at[s]] for s, v in goal.items()}
            value -= fee
            cash = value - sum(goal.values()) * scale
        out[p.dates[i]] = value
    return pd.Series(out)


def stats(nav, dates, rf=None):
    """nav: (phiên, ...) -> dict mảng cagr, vol, sharpe (trên lãi vượt phi rủi ro nếu có rf), max_drawdown."""
    nav = np.asarray(nav, float)
    r = nav[1:] / nav[:-1] - 1
    e = r - (rf[1:].reshape(-1, *[1] * (nav.ndim - 1)) if rf is not None else 0)
    years = (dates[-1] - dates[0]).days / 365.25
    return {"cagr": (nav[-1] / nav[0]) ** (1 / years) - 1, "vol": r.std(0, ddof=1) * YEAR ** .5,
            "sharpe": e.mean(0) / e.std(0, ddof=1) * YEAR ** .5,
            "max_drawdown": (nav / np.maximum.accumulate(nav, 0) - 1).min(0)}
