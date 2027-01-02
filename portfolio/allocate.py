"""Ước lượng hiệp phương sai và các cách chia vốn không cần dự báo lãi: IV, ERC, HRP, phương sai nhỏ nhất, CVaR nhỏ nhất."""
import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf


def fill(returns):
    """Ô thiếu lấp bằng trung bình các mã trong chính ngày đó (như risk.covariance)."""
    r = returns.dropna(how="all")
    return r.apply(lambda c: c.fillna(r.mean(axis=1)))


def covariance(returns, kind="lw", factors=5):
    """kind: sample | lw (Ledoit-Wolf) | mp (khử nhiễu Marchenko-Pastur) | pca (nhân tố PCA + phần riêng)."""
    x = returns.to_numpy()
    if kind == "lw":
        return pd.DataFrame(LedoitWolf().fit(x).covariance_, returns.columns, returns.columns)
    cov = np.cov(x, rowvar=False)
    if kind != "sample":
        sd = np.sqrt(np.diag(cov))
        values, vectors = np.linalg.eigh(cov / np.outer(sd, sd))
        if kind == "mp":
            noise = 1 - values[-1] / len(values)  # phương sai còn lại sau khi bỏ nhân tố thị trường
            keep = values > noise * (1 + np.sqrt(x.shape[1] / x.shape[0])) ** 2
        else:
            keep = np.arange(len(values)) >= len(values) - factors
        corr = (vectors[:, keep] * values[keep]) @ vectors[:, keep].T
        np.fill_diagonal(corr, 1.0)
        cov = corr * np.outer(sd, sd)
    return pd.DataFrame(cov, returns.columns, returns.columns)


def cap(weights, limit):
    """Trần mỗi mã, phần dư chia lại theo tỷ lệ; không đủ mã thì phần còn lại là tiền mặt."""
    w = pd.Series(weights, dtype=float).clip(lower=0)
    total = min(1.0, limit * len(w))
    w = w / w.sum() * total
    for _ in range(len(w)):
        over = w >= limit - 1e-12
        if w.max() <= limit + 1e-12 or over.all():
            break
        free = w[~over]
        w[over] = limit
        w[~over] = free / free.sum() * (total - limit * over.sum())
    return w.clip(upper=limit)


def inverse_vol(cov):
    return pd.Series(1 / np.sqrt(np.diag(cov)), cov.index)


def risk_parity(cov, steps=500):
    """ERC: mỗi mã góp phần rủi ro như nhau (hạ tọa độ tuần hoàn, luôn có đúng một nghiệm dương)."""
    c = cov.to_numpy() / np.diag(cov).mean()
    x = 1 / np.sqrt(np.diag(c))
    for _ in range(steps):
        old = x.copy()
        for i in range(len(x)):
            rest = c[i] @ x - c[i, i] * x[i]
            x[i] = (-rest + np.sqrt(rest ** 2 + 4 * c[i, i] / len(x))) / (2 * c[i, i])
        if np.abs(x - old).max() < 1e-10:
            break
    return pd.Series(x / x.sum(), cov.index)


def hrp(cov):
    """Hierarchical Risk Parity (López de Prado 2016): xếp mã theo cụm rồi chia đôi rủi ro từ trên xuống."""
    c = cov.to_numpy()
    if len(c) < 3:
        return inverse_vol(cov)
    sd = np.sqrt(np.diag(c))
    distance = np.sqrt(np.clip((1 - c / np.outer(sd, sd)) / 2, 0, None))
    np.fill_diagonal(distance, 0.0)
    order = leaves_list(linkage(squareform(distance, checks=False), "single"))
    w = np.ones(len(c))

    def variance(items):
        part = c[np.ix_(items, items)]
        iv = 1 / np.diag(part)
        iv = iv / iv.sum()
        return iv @ part @ iv

    stack = [order]
    while stack:
        items = stack.pop()
        if len(items) < 2:
            continue
        left, right = items[:len(items) // 2], items[len(items) // 2:]
        a, b = variance(left), variance(right)
        w[left] *= b / (a + b)
        w[right] *= a / (a + b)
        stack += [left, right]
    return pd.Series(w, cov.index)


def min_variance(cov, limit=0.10):
    n = len(cov)
    total = min(1.0, limit * n)
    w = cp.Variable(n)
    root = np.linalg.cholesky(cov.to_numpy() * 252 + 1e-9 * np.eye(n))
    cp.Problem(cp.Minimize(cp.sum_squares(root.T @ w)), [cp.sum(w) == total, w >= 0, w <= limit]).solve(solver=cp.CLARABEL)
    return pd.Series(np.clip(w.value, 0, limit), cov.index)


def min_cvar(returns, limit=0.10, level=0.95):
    """Lỗ trung bình của 5% ngày tệ nhất nhỏ nhất (Rockafellar-Uryasev)."""
    x = returns.to_numpy()
    n = x.shape[1]
    w, var, tail = cp.Variable(n), cp.Variable(), cp.Variable(len(x), nonneg=True)
    cost = var + cp.sum(tail) / ((1 - level) * len(x))
    cp.Problem(cp.Minimize(cost), [tail >= -x @ w - var, cp.sum(w) == min(1.0, limit * n), w >= 0, w <= limit]).solve(
        solver=cp.CLARABEL)
    return pd.Series(np.clip(w.value, 0, limit), returns.columns)


METHODS = {"equal": "Chia đều", "inverse_vol": "Nghịch đảo biến động", "erc": "Chia đều rủi ro (ERC)", "hrp": "HRP",
           "min_variance": "Phương sai nhỏ nhất", "min_cvar": "CVaR nhỏ nhất"}


def weights(method, returns, limit=0.10):
    """returns: lợi suất ngày đã lấp của đúng các mã được chọn. Tổng = 1, hoặc ít hơn khi quá ít mã."""
    if method == "min_cvar":
        return min_cvar(returns, limit)
    if method == "equal":
        return cap(pd.Series(1.0, returns.columns), limit)
    cov = covariance(returns)
    if method == "min_variance":
        return min_variance(cov, limit)
    return cap({"inverse_vol": inverse_vol, "erc": risk_parity, "hrp": hrp}[method](cov), limit)
