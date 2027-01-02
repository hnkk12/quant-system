"""V5: mô hình HAR dự báo biến động S&P 500 tháng tới, tỷ trọng = min(1, mục tiêu / dự báo).

Phương sai ngày = bình phương lợi suất; hồi quy phương sai trung bình 22 phiên tới theo phương sai 1, 5, 22 phiên
gần nhất, cửa sổ mở rộng, chỉ dùng mẫu đã biết đủ tại ngày dự báo.
"""
import numpy as np
import pandas as pd

from engine.types import CASH, WEIGHT_COLUMNS

HORIZON = 22
TARGET = 0.15
MIN_OBS = 750  # khoảng 3 năm mẫu trước khi dự báo


def forecast(close, dates, horizon=HORIZON, min_obs=MIN_OBS):
    """close: Series giá theo ngày. Trả Series biến động NĂM dự báo tại từng ngày (NaN nếu thiếu lịch sử)."""
    v = close.sort_index().pct_change() ** 2
    x = pd.DataFrame({"c": 1.0, "d": v, "w": v.rolling(5).mean(), "m": v.rolling(22).mean()})
    y = v.rolling(horizon).mean().shift(-horizon)
    values, target = x.to_numpy(), y.to_numpy()
    out = {}
    for date in pd.DatetimeIndex(dates):
        i = v.index.searchsorted(date, side="right") - 1
        end = i - horizon + 1  # mẫu j <= i - horizon có kỳ đích kết thúc <= i
        if i < 0 or end <= 0:
            out[date] = np.nan
            continue
        ok = np.isfinite(values[:end]).all(axis=1) & np.isfinite(target[:end])
        if ok.sum() < min_obs or not np.isfinite(values[i]).all():
            out[date] = np.nan
            continue
        coef = np.linalg.lstsq(values[:end][ok], target[:end][ok], rcond=None)[0]
        out[date] = float(np.sqrt(max(values[i] @ coef, 1e-6) * 252))
    return pd.Series(out, dtype=float)


def exposure(benchmark, dates, target=TARGET):
    """Series tỷ trọng 0..1 tại mỗi ngày; chưa dự báo được thì 1."""
    close = benchmark.set_index("date")["adj_close"]
    return (target / forecast(close, dates)).clip(upper=1.0).fillna(1.0)


def weights(benchmark, dates, target=TARGET):
    """Bảng weights: chỉ số theo tỷ trọng HAR, phần còn lại là tiền mặt."""
    name = benchmark["symbol"].iloc[0]
    rows = [(d, name, float(w)) for d, w in exposure(benchmark, dates, target).items()]
    out = pd.DataFrame(rows, columns=WEIGHT_COLUMNS)
    out["signal_date"] = out["signal_date"].astype("datetime64[ns]")
    return out


def scale(portfolio, scales, dates):
    """V6: tại mỗi ngày trong `dates`, lấy danh mục gần nhất của `portfolio` nhân tỷ trọng HAR của ngày đó."""
    groups = dict(tuple(portfolio.groupby("signal_date")))
    keys = pd.DatetimeIndex(sorted(groups))
    frames = []
    for date in pd.DatetimeIndex(dates):
        i = keys.searchsorted(date, side="right") - 1
        if i < 0:
            continue
        g = groups[keys[i]]
        g = g[g["symbol"] != CASH]
        frames.append(g.assign(signal_date=date, weight=g["weight"] * float(scales[date]))[WEIGHT_COLUMNS])
    out = pd.concat(frames, ignore_index=True)
    out["signal_date"] = out["signal_date"].astype("datetime64[ns]")
    return out
