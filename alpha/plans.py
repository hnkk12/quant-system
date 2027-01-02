"""Tỷ trọng của các phương án F0 (docs/nghien_cuu/PHUONG_AN_F0.md). Mỗi hàm trả bảng `weights`;
tại ngày t chỉ dùng dữ liệu tới t."""
import numpy as np
import pandas as pd

from alpha.stocks import quality_score
from engine.types import CASH, WEIGHT_COLUMNS
from features.price import wide
from features.universe import crypto_universe
from portfolio.construct import cap_weights, select
from risk.covariance import covariance, daily_returns

MA_DAYS = 200
MAX_SECTOR = 0.30
BTC, ETH = "BTCUSDT", "ETHUSDT"


def _weights(rows):
    out = pd.DataFrame(rows, columns=WEIGHT_COLUMNS)
    out["signal_date"] = pd.to_datetime(out["signal_date"]).astype("datetime64[ns]")
    return out.assign(symbol=out["symbol"].astype("str"), weight=out["weight"].astype(float))


def _rows(date, w):
    return [(date, s, float(v)) for s, v in sorted(w.items()) if v > 0] or [(date, CASH, 0.0)]


def above_ma(prices, window=MA_DAYS):
    """Ma trận bool [ngày, mã]: adj_close trên trung bình `window` dòng. Chưa đủ lịch sử là False."""
    adj = wide(prices, "adj_close")
    return adj > adj.rolling(window, min_periods=int(0.95 * window)).mean()


def _asof(table, date):
    i = table.index.searchsorted(pd.Timestamp(date), side="right") - 1
    return table.iloc[i] if i >= 0 else table.iloc[0] * np.nan


def top_equal(features, dates, column, n, ascending=False, market_up=None):
    """n mã đứng đầu `column`, chia đều 1/n, trần ngành 30%. market_up: Series bool; False = toàn tiền mặt.

    column="quality" là điểm chất lượng của công thức gốc.
    """
    rows = []
    groups = dict(tuple(features[features["date"].isin(dates)].groupby("date")))
    for date in pd.DatetimeIndex(dates):
        if market_up is not None and not bool(_asof(market_up, date)):
            rows.append((date, CASH, 0.0))
            continue
        g = groups[date].set_index("symbol")
        score = quality_score(g) if column == "quality" else g[column].astype(float)
        ranked = score.dropna().sort_index().sort_values(ascending=ascending, kind="stable").index.tolist()
        chosen = select(ranked, set(), n, sectors=g["sector"].fillna("Unknown").to_dict(),
                        max_per_sector=int(MAX_SECTOR * n + 1e-9))
        rows += _rows(date, {s: 1 / n for s in chosen})
    return _weights(rows)


def top_adv(features, dates, n=15, inverse_vol=False):
    """Tham chiếu (không phải phương án): n mã giá trị giao dịch cao nhất, không trần ngành."""
    rows = []
    groups = dict(tuple(features[features["date"].isin(dates)].groupby("date")))
    for date in pd.DatetimeIndex(dates):
        top = groups[date].dropna(subset=["adv"]).nlargest(n, "adv").set_index("symbol")
        raw = 1 / top["vol"].fillna(top["vol"].median()) if inverse_vol else pd.Series(1.0, index=top.index)
        rows += _rows(date, (raw / raw.sum()).to_dict())
    return _weights(rows)


def index_filter(benchmark, dates):
    """S4: giữ chỉ số khi trên trung bình 200 ngày, ngược lại tiền mặt."""
    up = above_ma(benchmark).iloc[:, 0]
    name = benchmark["symbol"].iloc[0]
    rows = []
    for date in pd.DatetimeIndex(dates):
        rows += _rows(date, {name: 1.0} if bool(_asof(up, date)) else {})
    return _weights(rows)


def coin_filter(prices, dates, coins):
    """C1, C2: mỗi coin một phần bằng nhau, coin dưới trung bình 200 ngày thì phần đó là tiền mặt."""
    up = above_ma(prices[prices["symbol"].isin(coins)])
    rows = []
    for date in pd.DatetimeIndex(dates):
        now = _asof(up, date)
        rows += _rows(date, {s: 1 / len(coins) for s in coins if bool(now.get(s, False))})
    return _weights(rows)


def trend_basket(prices, dates, universe_cfg, limits, n=10, cov_window=365):
    """C3: top n theo thanh khoản, nghịch đảo biến động trên cả n, trần mỗi coin, coin dưới MA200 để tiền mặt,
    rồi co theo biến động mục tiêu."""
    universe = crypto_universe(prices, pd.DatetimeIndex(dates), {**universe_cfg, "top_n": n})
    held = prices[prices["symbol"].isin(universe["symbol"].unique())]
    returns, up = daily_returns(held), above_ma(held)
    min_obs = cov_window // 2
    groups = {d: g["symbol"].tolist() for d, g in universe.groupby("date")}
    rows = []
    for date in pd.DatetimeIndex(dates):
        names = groups.get(date, [])
        vol = returns.loc[:date].iloc[-cov_window:][names].std() * np.sqrt(365)
        vol = vol.where(returns.loc[:date].iloc[-cov_window:][names].count() >= min_obs)
        w = pd.Series(dtype=float)
        if vol.notna().any():
            w = cap_weights(1 / vol.fillna(vol.median()), 1.0, limits["max_weight"])
            now = _asof(up, date)
            w = w[[s for s in w.index if bool(now.get(s, False))]]
        if len(w):
            cov = covariance(returns, date, list(w.index), cov_window, min_obs) * 365
            diag = np.diag(cov)
            fill = float(np.median(diag)) if len(diag) else 1.0
            full = cov.reindex(index=w.index, columns=w.index).fillna(0.0).to_numpy()
            for k, s in enumerate(w.index):
                if s not in cov.index:
                    full[k, k] = fill
            total = float(np.sqrt(w.to_numpy() @ full @ w.to_numpy()))
            if total > limits["target_vol_annual"]:
                w *= limits["target_vol_annual"] / total
        rows += _rows(date, w.to_dict())
    return _weights(rows)


def vol_target(prices, dates, symbol=BTC, target=0.40, window=30):
    """C4: tỷ trọng = min(1, mục tiêu / biến động `window` ngày quy năm)."""
    adj = wide(prices[prices["symbol"] == symbol], "adj_close")
    vol = adj.pct_change().rolling(window, min_periods=window).std()[symbol] * np.sqrt(365)
    rows = []
    for date in pd.DatetimeIndex(dates):
        v = _asof(vol, date)
        rows += _rows(date, {symbol: min(1.0, target / v)} if v > 0 else {})
    return _weights(rows)


def weekly_dates(calendar, start, weekday=6):
    """Mỗi tuần một ngày (mặc định Chủ nhật), thêm ngày bắt đầu."""
    days = pd.DatetimeIndex(calendar).unique().sort_values()
    start = pd.Timestamp(start)
    return pd.DatetimeIndex([start]).union(days[(days > start) & (days.day_of_week == weekday)])


def shift_dates(weights, calendar, sessions):
    """Dời ngày cân lại `sessions` phiên về sau (cùng danh mục, thực hiện muộn hơn)."""
    days = pd.DatetimeIndex(calendar).unique().sort_values()
    moved = {d: days[min(days.searchsorted(d) + sessions, len(days) - 1)]
             for d in pd.DatetimeIndex(weights["signal_date"].unique())}
    return weights.assign(signal_date=weights["signal_date"].map(moved).astype("datetime64[ns]"))


def combine(curves, targets, rates, dates, rf=None, vol_window=None, min_vol_obs=60):
    """Gộp đường vốn các phần, cân lại cuối quý trên lịch `dates`, trừ phí theo giá trị chuyển.

    curves: {tên: Series vốn theo ngày}; targets: {tên: tỷ trọng}, phần còn lại là tiền mặt lãi `rf`.
    vol_window: thay targets bằng tỷ trọng nghịch đảo biến động (P2), thiếu lịch sử thì giữ targets.
    """
    dates = pd.DatetimeIndex(dates)
    names = list(curves)
    values = pd.DataFrame({k: c.reindex(c.index.union(dates)).ffill().reindex(dates) for k, c in curves.items()})
    returns = values.pct_change().fillna(0.0)
    history = pd.DataFrame(curves).sort_index().ffill().reindex(
        pd.DatetimeIndex(sorted({d for c in curves.values() for d in c.index if d.day_of_week < 5}))).ffill()
    cash_rate = pd.Series(0.0, index=dates) if rf is None else rf.reindex(dates).fillna(0.0)
    quarters = set(pd.Series(dates, index=dates).groupby(dates.to_period("Q")).max())

    def target(date):
        if vol_window:
            r = history.loc[:date].pct_change(fill_method=None).iloc[-vol_window:].dropna()
            if len(r) >= min_vol_obs and (r.std() > 0).all():
                inverse = 1 / r.std()
                return (inverse / inverse.sum())[names]
        return pd.Series(targets, dtype=float)[names]

    hold, cash, out = pd.Series(0.0, index=names), 1.0, []
    for i, date in enumerate(dates):
        hold *= 1 + returns.iloc[i]
        if i:
            cash *= 1 + cash_rate.iloc[i]
        total = hold.sum() + cash
        if i == 0 or date in quarters:
            wanted = target(date) * total
            fee = float(sum(abs(wanted[k] - hold[k]) * rates[k] for k in names))
            hold, cash = wanted, total - wanted.sum() - fee
            total -= fee
        out.append(total)
    return pd.Series(out, index=dates)
