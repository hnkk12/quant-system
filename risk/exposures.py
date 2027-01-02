"""Phơi nhiễm của danh mục: beta, ngành, và các đặc trưng (vốn hóa, đà tăng, giá trị) nhận từ ngoài."""
import numpy as np
import pandas as pd

from .covariance import window_returns


def betas(returns, benchmark_returns, asof, symbols, window, min_obs):
    """Beta từng mã so với mốc; mã không đủ quan sát thì không có trong kết quả."""
    r = window_returns(returns, asof, symbols, window, min_obs)
    b = benchmark_returns.reindex(r.index).to_numpy()[:, None]
    ok = r.notna().to_numpy(dtype=bool) & np.isfinite(b.astype(float))
    x, y = np.where(ok, r.to_numpy(), 0.0), np.where(ok, b, 0.0)
    n = ok.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = (x * y).sum(axis=0) - x.sum(axis=0) * y.sum(axis=0) / n
        var = (y * y).sum(axis=0) - y.sum(axis=0) ** 2 / n
        out = pd.Series(cov / var, index=r.columns, dtype=float)
    return out[(n >= min_obs) & (var > 0)]


def sector_weights(weights, sectors):
    w = pd.Series(weights, dtype=float)
    return w.groupby([sectors.get(s, "Unknown") for s in w.index]).sum()


def exposures(weights, asof, beta=None, sectors=None, features=None):
    """features: DataFrame `date, symbol, <đặc trưng>...`; lấy dòng mới nhất có date <= asof của mỗi mã.

    Đặc trưng là trung bình theo tỷ trọng trên phần có số liệu; `coverage` là tỷ trọng có số liệu.
    """
    w = pd.Series(weights, dtype=float)
    out = {"invested": float(w.sum()), "coverage": {}}
    if beta is not None:
        known = w.index.intersection(beta.index)
        out["beta"] = float((w[known] * beta[known]).sum())
        out["coverage"]["beta"] = float(w[known].sum())
    if sectors is not None:
        out["sector"] = sector_weights(w, sectors)
    if features is not None:
        past = features[features["date"] <= pd.Timestamp(asof)].sort_values("date")
        latest = past.groupby("symbol").tail(1).set_index("symbol").drop(columns="date")
        table = latest.reindex(w.index)
        values = {}
        for column in table.columns:
            ok = table[column].notna()
            covered = w[ok].sum()
            out["coverage"][column] = float(covered)
            values[column] = float((w[ok] * table[column][ok]).sum() / covered) if covered > 0 else np.nan
        out["features"] = pd.Series(values, dtype=float)
    return out
