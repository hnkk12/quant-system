"""Phân tích tín hiệu (PLAN 6.4). Nhãn lợi nhuận tương lai không bao giờ vượt ngày cuối của `prices`."""
import numpy as np
import pandas as pd

from features.price import row_at, wide

MIN_IC_NAMES = 5
GROUPS = 5


def forward_returns(prices, dates, months):
    """date, symbol, fwd: từ close t đến close t + `months` tháng. Hết giá giữa chừng thì lấy giá cuối.

    Kỳ chưa đủ dữ liệu thì không có dòng.
    """
    adj = wide(prices, "adj_close")
    filled = adj.ffill()
    frames = []
    for date in pd.DatetimeIndex(dates):
        end = date + pd.DateOffset(months=months)
        if date.is_month_end or (date + pd.offsets.BDay(1)).month != date.month:
            end = end + pd.offsets.MonthEnd(0)
        i = row_at(adj.index, date)
        if i < 0 or end > adj.index[-1] + pd.Timedelta(days=3):
            continue
        fwd = (filled.iloc[row_at(adj.index, end)] / adj.iloc[i] - 1).dropna()
        frames.append(pd.DataFrame({"date": date, "symbol": fwd.index, "fwd": fwd.to_numpy()}))
    columns = ["date", "symbol", "fwd"]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)


def newey_west_t(x, lags):
    """t-stat của trung bình, hiệu chỉnh tự tương quan (cho nhãn chồng nhau)."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(x)
    if n < 3:
        return np.nan
    e = x - x.mean()
    var = e @ e / n
    for lag in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / n
    return float(x.mean() / np.sqrt(var / n)) if var > 0 else np.nan


def _merged(scores, fwd):
    return scores.merge(fwd, left_on=["signal_date", "symbol"], right_on=["date", "symbol"])


def ic_series(scores, fwd, column="score"):
    """Theo ngày: ic (Pearson), rank_ic (Spearman), n."""
    rows = []
    for date, g in _merged(scores, fwd).groupby("signal_date"):
        g = g[[column, "fwd"]].dropna().astype(float)
        if len(g) >= MIN_IC_NAMES and g[column].nunique() > 1 and g["fwd"].nunique() > 1:
            rows.append((date, g[column].corr(g["fwd"]), g[column].rank().corr(g["fwd"].rank()), len(g)))
    return pd.DataFrame(rows, columns=["date", "ic", "rank_ic", "n"])


def ic_summary(scores, prices, columns, horizons=(1, 3, 6)):
    """Một dòng mỗi (tín hiệu, horizon tháng). Tín hiệu tính hàng tháng nên trễ Newey-West = horizon - 1."""
    dates = scores["signal_date"].unique()
    rows = []
    for months in horizons:
        fwd = forward_returns(prices, dates, months)
        for column in columns:
            s = ic_series(scores, fwd, column)
            rows.append((column, months, len(s), s["ic"].mean(), s["rank_ic"].mean(),
                         newey_west_t(s["ic"], months - 1), newey_west_t(s["rank_ic"], months - 1),
                         s["n"].mean()))
    return pd.DataFrame(rows, columns=["signal", "months", "periods", "ic", "rank_ic", "t_ic", "t_rank_ic",
                                       "names"])


def quantiles(scores, fwd, column="score"):
    """Lợi nhuận trung bình kỳ sau theo 5 nhóm điểm (5 = cao nhất), chênh nhóm đầu-cuối và turnover nhóm đầu."""
    data = _merged(scores, fwd).dropna(subset=[column, "fwd"])
    by_date, tops = [], []
    for date, g in data.groupby("signal_date"):
        if len(g) < 2 * GROUPS:
            continue
        group = np.ceil(g[column].rank(method="first") / len(g) * GROUPS).astype(int)
        by_date.append(g["fwd"].groupby(group).mean())
    for _, g in scores.dropna(subset=[column]).groupby("signal_date"):
        if len(g) >= 2 * GROUPS:
            tops.append(set(g.nlargest(len(g) // GROUPS, column)["symbol"]))
    table = pd.DataFrame(by_date)
    turnover = np.mean([1 - len(a & b) / len(b) for a, b in zip(tops, tops[1:])]) if len(tops) > 1 else np.nan
    if table.empty:
        return pd.Series(dtype=float), {"spread": np.nan, "t_spread": np.nan, "turnover": turnover, "periods": 0}
    spread = table[GROUPS] - table[1]
    return table.mean(), {"spread": float(spread.mean()), "t_spread": newey_west_t(spread, 0),
                          "turnover": turnover, "periods": len(table)}


def signal_correlation(scores, columns):
    """Tương quan hạng cắt ngang giữa các tín hiệu, trung bình theo ngày."""
    matrices = [g[columns].rank().corr() for _, g in scores.groupby("signal_date") if len(g) >= MIN_IC_NAMES]
    if not matrices:
        return pd.DataFrame(index=columns, columns=columns, dtype=float)
    return sum(m.fillna(0) for m in matrices) / len(matrices)
