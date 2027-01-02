"""Trôi mô hình: IC gần đây và PSI (độ lệch phân bố) của đặc trưng."""
import numpy as np
import pandas as pd

from alpha.analysis import forward_returns, ic_series

FEATURES = {"stocks": ["mom_12_1", "roe", "fcf_margin", "ep"], "crypto": ["mom_6", "vol", "ma_ratio"]}


def recent_ic(scores, prices, months):
    """Trung bình rank IC 1 tháng của `months` kỳ gần nhất đã có kết quả; (giá trị, số kỳ, kỳ cuối)."""
    fwd = forward_returns(prices, scores["signal_date"].unique(), 1)
    s = ic_series(scores, fwd, "score")
    if s.empty:
        return np.nan, 0, None
    last = s.sort_values("date").tail(months)
    return float(last["rank_ic"].mean()), len(last), last["date"].iloc[-1]


def psi(reference, current, bins=10):
    """Population stability index theo nhóm phân vị của `reference`."""
    reference, current = reference.dropna().to_numpy(float), current.dropna().to_numpy(float)
    if len(reference) < bins * 5 or len(current) < bins:
        return np.nan
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1))[1:-1])
    share = [np.bincount(np.searchsorted(edges, x), minlength=len(edges) + 1) / len(x) for x in (reference, current)]
    a, b = (np.clip(v, 1e-4, None) for v in share)
    return float(((b - a) * np.log(b / a)).sum())


def feature_psi(features, market, cutoff, months=6):
    """Tham chiếu: mọi kỳ trước `cutoff`; hiện tại: `months` kỳ cuối."""
    dates = np.sort(features["date"].unique())
    ref = features[features["date"] < pd.Timestamp(cutoff)]
    now = features[features["date"].isin(dates[-months:])]
    return {c: psi(ref[c].astype(float), now[c].astype(float)) for c in FEATURES[market] if c in features}
