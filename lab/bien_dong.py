"""L3: dự báo phân phối lãi lỗ 1/3/12 tháng của một danh mục từ chuỗi lãi ngày. Hàm dùng cho web: `outlook`.

Lãi kỳ vọng là GIẢ ĐỊNH (tham số `mean`), không phải dự báo: phân phối được dời để trung bình lãi đúng bằng giả định đó.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import norm

HORIZONS = {"1 tháng": 21, "3 tháng": 63, "12 tháng": 252}
LEVELS = (0.05, 0.25, 0.50, 0.75, 0.95)
LOSSES = (0.0, 0.10, 0.20, 0.30)
FLOOR, MIN_OBS, BLOCK, SIMS = 1e-6, 750, 21, 10000


# ---------- GJR-GARCH(1,1,1): đơn vị %, phiên giảm làm phương sai tăng nhiều hơn phiên tăng
def gjr_params(r):
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = arch_model(r * 100, mean="Constant", vol="GARCH", p=1, o=1, q=1, rescale=False).fit(disp="off")
    return fit.params.to_numpy()  # mu, omega, alpha, gamma, beta


def gjr_filter(r, params):
    """Phương sai (%^2) của phiên KẾ TIẾP tại từng ngày."""
    mu, omega, alpha, gamma, beta = params
    e = np.asarray(r, dtype=float) * 100 - mu
    push = omega + (alpha + gamma * (e < 0)) * e ** 2
    return lfilter([1.0], [1.0, -beta], push, zi=np.array([beta * np.mean(e[:252] ** 2)]))[0]


def gjr_mean(nxt, params, horizon):
    """Trung bình phương sai `horizon` phiên tới, đơn vị lợi suất^2."""
    mu, omega, alpha, gamma, beta = params
    p = min(alpha + gamma / 2 + beta, 0.9999)
    long = omega / (1 - p)
    return (long + (nxt - long) * (1 - p ** horizon) / (horizon * (1 - p)) + mu ** 2) / 1e4


# ---------- log-HAR trực tiếp cho kỳ h phiên
def loghar(r, horizon):
    """(phương sai ngày trung bình dự báo cho `horizon` phiên sau ngày cuối, giá trị khớp trong mẫu, vị trí mẫu)."""
    v = np.asarray(r, dtype=float) ** 2
    s = np.concatenate([[0.0], np.cumsum(v)])

    def mean(n):
        out = np.full(len(v), np.nan)
        out[n - 1:] = (s[n:] - s[:-n]) / n
        return out

    w, m, q, y = mean(5), mean(22), mean(66), mean(252)
    low = 0.01 * y + 1e-9
    x = np.column_stack([np.ones(len(v)), np.log(w + low), np.log(m + low), np.log(q + low), v / (w + low)])
    future = np.full(len(v), np.nan)
    future[:-horizon] = (s[1 + horizon:] - s[1:-horizon]) / horizon
    at = np.flatnonzero(np.isfinite(x).all(axis=1) & np.isfinite(future))
    if len(at) < MIN_OBS // 2:
        raise ValueError("chuỗi quá ngắn để dự báo")
    goal = np.log(np.maximum(future[at], FLOOR))
    coef = np.linalg.lstsq(x[at], goal, rcond=None)[0]
    fit = x[at] @ coef
    half = np.var(goal - fit, ddof=x.shape[1]) / 2
    low_, high_ = max(future[at].min(), FLOOR), future[at].max()
    return float(np.clip(np.exp(x[-1] @ coef + half), low_, high_)), np.clip(np.exp(fit + half), low_, high_), at


# ---------- các cách sinh mẫu: trả {h: mẫu log lãi, chưa chỉnh trung bình}
def normal_har(r, horizons, rng, n=SIMS, params=None):
    z = norm.ppf((np.arange(n) + 0.5) / n)
    return {h: z * np.sqrt(h * loghar(r, h)[0]) for h in horizons}


def normal_gjr(r, horizons, rng, n=SIMS, params=None):
    params = gjr_params(r) if params is None else params
    nxt, z = gjr_filter(r, params)[-1], norm.ppf((np.arange(n) + 0.5) / n)
    return {h: z * np.sqrt(h * gjr_mean(nxt, params, h)) for h in horizons}


def fhs_gjr(r, horizons, rng, n=SIMS, params=None):
    """Mô phỏng lịch sử có lọc: rút lại phần dư chuẩn hóa, biến động đi theo GJR-GARCH từ mức hiện tại."""
    params = gjr_params(r) if params is None else params
    mu, omega, alpha, gamma, beta = params
    var = gjr_filter(r, params)
    z = (np.asarray(r)[1:] * 100 - mu) / np.sqrt(var[:-1])
    z = (z - z.mean()) / z.std()
    s2, total, out = np.full(n, var[-1]), np.zeros(n), {}
    for k in range(1, max(horizons) + 1):
        e = np.sqrt(s2) * z[rng.integers(0, len(z), n)]
        total += np.log1p(np.maximum(e, -50.0) / 100)
        s2 = omega + (alpha + gamma * (e < 0)) * e ** 2 + beta * s2
        if k in horizons:
            out[k] = total.copy()
    return out


def fhs_direct(r, horizons, rng, n=SIMS, params=None):
    """Mô phỏng lịch sử có lọc ở đúng kỳ h: lãi h phiên trong quá khứ chia biến động khớp lúc đó, nhân biến động dự báo hôm nay."""
    total, out = np.concatenate([[0.0], np.cumsum(np.log1p(np.asarray(r, dtype=float)))]), {}
    for h in horizons:
        now, fit, at = loghar(r, h)
        z = (total[at + 1 + h] - total[at + 1]) / np.sqrt(h * fit)
        out[h] = (z - z.mean())[rng.integers(0, len(z), n)] * np.sqrt(h * now)
    return out


def block_all(r, horizons, rng, n=SIMS, params=None):
    """Bootstrap khối 21 phiên trên toàn bộ lịch sử, không nhìn biến động hiện tại."""
    x = np.log1p(np.asarray(r, dtype=float))
    s = np.concatenate([[0.0], np.cumsum(x - x.mean())])
    blocks = s[BLOCK:] - s[:-BLOCK]
    pick = np.cumsum(blocks[rng.integers(0, len(blocks), (n, max(horizons) // BLOCK))], axis=1)
    return {h: pick[:, h // BLOCK - 1] for h in horizons}


def block_10y(r, horizons, rng, n=SIMS, params=None):
    return block_all(r[-2520:], horizons, rng, n)


METHODS = {"normal_har": normal_har, "normal_gjr": normal_gjr, "fhs_gjr": fhs_gjr, "fhs_direct": fhs_direct,
           "block_all": block_all, "block_10y": block_10y}


def shift(sample, mean, horizon):
    """Mẫu log lãi -> lãi đơn, dời để trung bình đúng bằng lãi kỳ vọng giả định `mean` (mỗi năm, tính kép)."""
    grow = np.exp(sample)
    return grow * (1 + mean) ** (horizon / 252) / grow.mean() - 1


# ---------- dùng cho web
WEB_METHOD, WEB_MEAN = "block_10y", 0.08
# kết quả kiểm định đã khóa (report/lab/bien-dong/bao_phu.csv): chỉ kỳ 12 tháng qua cả ba mẫu
PASSED = {21: (False, "đúng về trung bình nhưng các lần vượt khoảng dồn cục lúc thị trường xấu"),
          63: (False, "các lần vượt khoảng dồn cục trên dữ liệu từ 1931"),
          252: (True, "qua cả ba mẫu, nhưng chỉ có 13, 19 và 97 kỳ độc lập")}


def outlook(returns, date=None, mean=WEB_MEAN, method=WEB_METHOD, sims=SIMS, seed=0):
    """Phân phối lãi lỗ 1/3/12 tháng của danh mục tính từ sau phiên `date` (mặc định: phiên cuối của chuỗi).

    returns: Series lãi ngày của danh mục theo tỷ trọng HIỆN TẠI (như `held` trong lab.bien_dong_l3a); chỉ dùng dữ liệu tới `date`.
    mean: lãi kỳ vọng mỗi năm, là giả định của người dùng. Trả bảng theo kỳ: q05..q95 (lãi đơn), lo0..lo30 (xác suất lỗ quá 0/10/20/30%),
    dat (cách này có qua kiểm định ở kỳ đó không) và ghi_chu. Kỳ có dat=False không được trình bày như dự báo đã kiểm.
    """
    r = returns.sort_index().dropna()
    r = r[r.index <= pd.Timestamp(date)] if date is not None else r
    if len(r) < MIN_OBS:
        raise ValueError(f"cần ít nhất {MIN_OBS} phiên, có {len(r)}")
    samples = METHODS[method](r, tuple(HORIZONS.values()), np.random.default_rng(seed), sims)
    rows = {}
    for label, h in HORIZONS.items():
        x = shift(samples[h], mean, h)
        ok, note = PASSED[h] if method == WEB_METHOD else (False, "bản này không được chọn cho web")
        rows[label] = {**{f"q{int(a * 100):02d}": q for a, q in zip(LEVELS, np.quantile(x, LEVELS))},
                       **{f"lo{int(a * 100)}": float((x < -a).mean()) for a in LOSSES}, "lai_gia_dinh": mean, "dat": ok, "ghi_chu": note}
    return pd.DataFrame(rows).T
