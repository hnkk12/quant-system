"""Đặc trưng giá tại các ngày chọn; mọi giá trị chỉ dùng dữ liệu tới ngày đó."""
import numpy as np
import pandas as pd

from risk.exposures import betas

GAP_LIMIT = 5  # giả định: giá cũ tối đa 5 dòng vẫn được dùng cho mốc quá khứ
MOMENTUM_MONTHS = (1, 3, 6, 12)


def wide(prices, column):
    return prices.pivot(index="date", columns="symbol", values=column).sort_index()


def row_at(index, date):
    """Vị trí dòng cuối cùng <= date, -1 nếu không có."""
    return index.searchsorted(pd.Timestamp(date), side="right") - 1


def signal_dates(calendar, freq, crypto=False):
    """Phiên cuối mỗi tháng (M) hoặc quý (Q). Kỳ cuối chỉ tính khi dữ liệu đã tới cuối kỳ."""
    days = pd.Series(pd.DatetimeIndex(calendar).unique().sort_values())
    periods = days.dt.to_period(freq)
    last = days.groupby(periods).max()
    end = last.index[-1].end_time.normalize()
    if not crypto:
        end = pd.offsets.BDay().rollback(end)
    return pd.DatetimeIndex(last if last.iloc[-1] >= end else last.iloc[:-1])


def price_features(prices, benchmark, dates, market="stocks", adv_window=60, ma_window=200):
    """date, symbol, mom_1/3/6/12, mom_12_1, rev_1, vol, beta, adv, ma_ratio, above_ma200.

    Chỉ mã có giá đúng ngày đó.
    """
    year = 252 if market == "stocks" else 365
    adj = wide(prices, "adj_close")
    filled = adj.ffill(limit=GAP_LIMIT)
    returns = adj.pct_change()
    bench = benchmark.set_index("date")["adj_close"].sort_index().pct_change()
    value = wide(prices, "close") * wide(prices, "volume")
    adv = value.rolling(adv_window, min_periods=adv_window // 2).mean()
    ma = adj.rolling(ma_window, min_periods=int(0.95 * ma_window)).mean()
    empty = pd.Series(np.nan, index=adj.columns)

    frames = []
    for date in pd.DatetimeIndex(dates):
        i = row_at(adj.index, date)
        if i < 0:
            continue
        now = adj.iloc[i]

        def past(months):
            j = row_at(adj.index, date - pd.DateOffset(months=months))
            return filled.iloc[j] if j >= 0 else empty

        data = {f"mom_{m}": now / past(m) - 1 for m in MOMENTUM_MONTHS}
        data["mom_12_1"] = past(1) / past(12) - 1
        data["rev_1"] = -data["mom_1"]
        window = returns.iloc[max(i - year + 1, 0):i + 1]
        data["vol"] = (window.std() * np.sqrt(year)).where(window.notna().sum() >= year // 2)
        data["beta"] = betas(returns, bench, date, list(adj.columns), year, year // 2)
        data["adv"] = adv.iloc[i]
        data["ma_ratio"] = now / ma.iloc[i] - 1
        frame = pd.DataFrame(data).reindex(adj.columns)[now.notna().to_numpy()]
        frame["above_ma200"] = frame["ma_ratio"] > 0
        frames.append(frame.rename_axis("symbol").reset_index().assign(date=adj.index[i]))
    columns = ["date", "symbol", *[f"mom_{m}" for m in MOMENTUM_MONTHS], "mom_12_1", "rev_1", "vol", "beta",
               "adv", "ma_ratio", "above_ma200"]
    return pd.concat(frames, ignore_index=True)[columns] if frames else pd.DataFrame(columns=columns)
