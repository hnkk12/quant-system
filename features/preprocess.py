"""Winsorize, z-score, trung hòa ngành và vốn hóa. Mỗi lần gọi là một ngày (cắt ngang)."""
import numpy as np
import pandas as pd


def winsorize(s, limits=(0.01, 0.99)):
    return s.clip(s.quantile(limits[0]), s.quantile(limits[1]))


def zscore(s):
    std = s.std()
    return (s - s.mean()) / std if std > 0 else s * 0.0


def neutralize(s, sectors, size):
    """Phần dư sau hồi quy lên biến giả ngành và log vốn hóa."""
    codes, groups = pd.factorize(sectors.fillna("Unknown").to_numpy(dtype=object), sort=True)
    x = np.zeros((len(s), len(groups) + 1))
    x[np.arange(len(s)), codes] = 1.0
    x[:, -1] = size.fillna(size.mean()).fillna(0).to_numpy()
    coef = np.linalg.lstsq(x, s.to_numpy(), rcond=None)[0]
    return pd.Series(s.to_numpy() - x @ coef, index=s.index)


def process(s, sectors=None, size=None, limits=(0.01, 0.99)):
    """NaN giữ nguyên NaN và không tham gia ước lượng."""
    ok = s.dropna().astype(float)
    if ok.empty:
        return s.astype(float)
    out = zscore(winsorize(ok, limits))
    if sectors is not None:
        out = neutralize(out, sectors[ok.index], size[ok.index].astype(float))
        out = zscore(out.where(out.abs() > 1e-12, 0.0))
    return out.reindex(s.index)
