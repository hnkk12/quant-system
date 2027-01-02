"""M1. Mô hình rủi ro nhân tố kiểu Barra USE4S: hồi quy chéo mỗi ngày, hiệp phương sai nhân tố, rủi ro riêng.

Ngày t dùng độ phơi nhiễm của phiên cuối tuần TRƯỚC t. Tham số lấy từ tài liệu USE4, không dò.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

STYLES = ["beta", "size", "nonlinear_size", "momentum", "residual_vol", "book_to_price", "earnings_yield", "growth",
          "leverage", "liquidity", "dividend_yield"]
VOL_HALF, VOL_LAGS, CORR_HALF, CORR_LAGS, VRA_HALF = 84, 5, 504, 2, 42
SPEC_HALF, SPEC_LAGS, SPEC_AUTO_HALF, SHRINK_Q = 84, 5, 252, 0.1
EIGEN_SIMS, EIGEN_SCALE = 100, 1.0  # USE4 dùng bản chỉnh nhẹ (B7), không nhân 1,4
MIN_DAYS = 252       # số phiên có lãi nhân tố trước khi dự báo
SPEC_WINDOW = 504


def standardize(x, cap, member):
    """Cắt đuôi 3 độ lệch chuẩn, trung bình theo vốn hóa bằng 0, độ lệch chuẩn đều bằng 1; thiếu thì 0."""
    v = np.where(member, x, np.nan)
    if np.isfinite(v).sum() < 30:
        return np.zeros(len(v))
    mid, mad = np.nanmedian(v), 1.4826 * np.nanmedian(np.abs(v - np.nanmedian(v)))
    if mad > 0:
        v = np.clip(v, mid - 3 * mad, mid + 3 * mad)
    ok = np.isfinite(v)
    w = np.where(ok, np.nan_to_num(cap), 0)
    v = v - (v[ok] * w[ok]).sum() / w[ok].sum()
    s = v[ok].std()
    return np.where(ok, v / s if s > 0 else 0, 0.0)


def _orthogonal(y, others, weight, member):
    """Phần của y không giải thích được bằng `others` (hồi quy có trọng số)."""
    a = np.column_stack([np.ones(member.sum())] + [o[member] for o in others])
    s = np.sqrt(weight[member])[:, None]
    out = np.zeros(len(y))
    out[member] = y[member] - a @ np.linalg.lstsq(a * s, y[member] * s[:, 0], rcond=None)[0]
    return out


def raw_styles(d, f):
    """{phong cách: bảng [tuần, mã]} chưa chuẩn hóa."""
    r, b = d.ret, d.bench.pct_change(fill_method=None)
    mb, mr = b.rolling(252, 126).mean(), r.rolling(252, 126).mean()
    cov = r.mul(b, axis=0).rolling(252, 126).mean() - mr.mul(mb, axis=0)
    vb = (b ** 2).rolling(252, 126).mean() - mb ** 2
    beta = cov.div(vb, axis=0)
    idio = np.sqrt((r.rolling(252, 126).var(ddof=0) - (beta ** 2).mul(vb, axis=0)).clip(lower=0))
    logs = np.log1p(r.clip(lower=-0.95))
    cash = (r - d.close.astype(float).pct_change(fill_method=None)).clip(0, 0.2)
    money = (d.close.astype(float) * d.volume).rolling(63, 21).median()
    at = lambda x: x.reindex(d.weeks)
    cap = at(d.mcap.astype(float))
    revenue = f["revenue"].where(f["revenue"] > 0)
    equity = f["equity"].where(f["equity"] > 0)
    return {"beta": at(beta), "size": np.log(cap), "momentum": at(logs.shift(21).rolling(231, 150).sum()),
            "residual_vol": at(idio), "book_to_price": f["equity"] / cap, "earnings_yield": f["net_income"] / cap,
            "growth": revenue / revenue.shift(52) - 1, "leverage": np.log(f["total_assets"] / equity),
            "liquidity": np.log((at(money) / cap).where(lambda v: v > 0)), "dividend_yield": at(cash.rolling(252, 126).sum())}


def exposures(d, f):
    """X[tuần, mã, nhân tố]; nhân tố = [thị trường, ngành..., phong cách...]. Kèm vốn hóa và mặt nạ mã tính được."""
    raw = {k: v.to_numpy(float) for k, v in raw_styles(d, f).items()}
    names = sorted(set(d.sector) - {"Unknown"})
    at = d.index.get_indexer(d.weeks)
    cap = d.mcap.to_numpy(float)[at]
    member = d.member[at] & np.isfinite(cap) & np.isfinite(raw["beta"]) & (d.sector != "Unknown").to_numpy()
    dummy = np.column_stack([(d.sector == s).to_numpy(float) for s in names])
    x = np.zeros((*member.shape, 1 + len(names) + len(STYLES)), np.float32)
    x[:, :, 0] = 1
    x[:, :, 1:1 + len(names)] = dummy
    for w in range(len(at)):
        k = member[w]
        if k.sum() < 100:
            continue
        z = {n: standardize(raw[n][w], cap[w], k) for n in STYLES if n != "nonlinear_size"}
        root = np.sqrt(np.nan_to_num(cap[w]))
        z["nonlinear_size"] = standardize(_orthogonal(z["size"] ** 3, [z["size"]], root, k), cap[w], k)
        z["residual_vol"] = standardize(_orthogonal(z["residual_vol"], [z["beta"], z["size"]], root, k), cap[w], k)
        for j, n in enumerate(STYLES):
            x[w, :, 1 + len(names) + j] = z[n]
    x[~member] = 0
    return SimpleNamespace(x=x, cap=cap, member=member, names=["market", *names, *STYLES], sectors=names,
                           at=at, weeks=d.weeks)


def regress(r, x, cap, sectors):
    """Một ngày: lãi nhân tố với ràng buộc tổng lãi ngành theo vốn hóa bằng 0. Trọng số căn bậc hai vốn hóa."""
    n = len(sectors)
    share = cap @ x[:, 1:1 + n]
    keep = np.flatnonzero(share > 0)
    k = x.shape[1]
    last = keep[-1]
    c = np.zeros((k, k - 1 - (n - len(keep))))  # f = c @ g: bỏ ngành cuối, ngành trống bằng 0
    cols = [0, *(1 + keep[:-1]), *range(1 + n, k)]
    for j, i in enumerate(cols):
        c[i, j] = 1
    for j, i in enumerate(keep[:-1]):
        c[1 + last, 1 + j] = -share[i] / share[last]
    s = cap ** 0.25
    a = (x @ c) * s[:, None]
    fit = r
    for _ in range(2):  # lần hai: kẹp lãi cực đoan để một mã không kéo cả nhân tố
        g = np.linalg.lstsq(a, fit * s, rcond=None)[0]
        e = r - x @ (c @ g)
        wide = 1.4826 * np.median(np.abs(e - np.median(e)))
        fit = x @ (c @ g) + np.clip(e, -5 * wide, 5 * wide)
    return c @ g


def factor_returns(d, e):
    """Lãi nhân tố [ngày, nhân tố], phần riêng [ngày, mã], R2 mỗi ngày."""
    r = d.ret.to_numpy(float)
    first = e.at[0] + 1
    week = np.searchsorted(e.at, np.arange(len(d.index)), side="left") - 1
    f = np.full((len(d.index), len(e.names)), np.nan)
    u = np.full(r.shape, np.nan)
    fit = np.full(len(d.index), np.nan)
    for t in range(first, len(d.index)):
        w = week[t]
        k = e.member[w] & np.isfinite(r[t])
        if k.sum() < 100:
            continue
        x = e.x[w][k].astype(float)
        f[t] = regress(r[t, k], x, e.cap[w][k], e.sectors)
        u[t, k] = r[t, k] - x @ f[t]
        q = np.sqrt(e.cap[w][k])
        fit[t] = 1 - (q * u[t, k] ** 2).sum() / (q * r[t, k] ** 2).sum()
    return pd.DataFrame(f, d.index, e.names), pd.DataFrame(u, d.index, d.columns), pd.Series(fit, d.index)


def decay(n, half):
    w = 0.5 ** (np.arange(n)[::-1] / half)
    return w / w.sum()


def _nw(x, half, lags):
    """Hiệp phương sai có trọng số mũ, cộng Newey-West. x: [ngày, k] không thiếu."""
    w = decay(len(x), half)
    x = x - w @ x
    out = (x * w[:, None]).T @ x
    for lag in range(1, lags + 1):
        c = (x[lag:] * w[lag:, None]).T @ x[:-lag]
        out += (1 - lag / (lags + 1)) * (c + c.T)
    return out


def _positive(c):
    v, q = np.linalg.eigh((c + c.T) / 2)
    return (q * np.maximum(v, max(v.max(), 0) * 1e-10)) @ q.T


def eigen_adjust(cov, days, rng, sims=EIGEN_SIMS, scale=EIGEN_SCALE):
    """Phụ lục B của USE4: mô phỏng xem phương sai của từng véc-tơ riêng bị ước lượng thấp bao nhiêu rồi bù lại."""
    v, q = np.linalg.eigh(cov)
    v = np.maximum(v, 1e-14)
    bias = np.zeros(len(v))
    for _ in range(sims):
        s = rng.standard_normal((days, len(v))) * np.sqrt(v)
        s = s.T @ s / days
        vs, qs = np.linalg.eigh(s)
        true = ((qs * v[:, None]) * qs).sum(0)
        bias += true / np.maximum(vs, 1e-14)
    gamma = scale * (np.sqrt(bias / sims) - 1) + 1
    return (q * (v * gamma ** 2)) @ q.T


def factor_covariance(f, multiplier=1.0, rng=None):
    """Hiệp phương sai NGÀY của lãi nhân tố tới dòng cuối của f."""
    f = f[np.isfinite(f).all(1)][-4 * CORR_HALF:]
    var = np.diag(_nw(f[-8 * VOL_HALF:], VOL_HALF, VOL_LAGS))
    var = np.maximum(var, 1e-12)
    c = _positive(_nw(f, CORR_HALF, CORR_LAGS))
    s = np.sqrt(np.diag(c))
    cov = c / np.outer(s, s) * np.sqrt(np.outer(var, var))
    if rng is not None:
        w = decay(len(f), CORR_HALF)
        cov = eigen_adjust(cov, int(1 / (w ** 2).sum()), rng)
    return cov * multiplier ** 2


def _median_abs(v, ok):
    out = np.zeros(v.shape[1])
    has = ok.any(0)
    out[has] = np.nanmedian(np.where(ok[:, has], np.abs(v[:, has]), np.nan), axis=0)
    return out


def specific_risk(u, x, cap, member, multiplier=1.0):
    """Biến động riêng NGÀY của từng mã. u: phần riêng [ngày, mã] tới hôm nay."""
    u = u[-SPEC_WINDOW:]
    ok = np.isfinite(u)
    v = np.where(ok, u, 0.0)
    w = decay(len(u), SPEC_HALF)[:, None] * ok
    total = w.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.where(ok, v - (w * v).sum(0) / total, 0.0)
        # một phiên công bố kết quả quá mạnh không được quyết định cả dự báo
        limit = 10 * 1.4826 * _median_abs(v, ok)
        v = np.clip(v, -limit, limit)
        var = (w * v ** 2).sum(0) / total
        a = decay(len(u), SPEC_AUTO_HALF)[:, None]
        base = (a * v ** 2).sum(0)
        serial = 1 + 2 * sum((1 - k / (SPEC_LAGS + 1)) * (a[k:] * v[k:] * v[:-k]).sum(0) / base
                             for k in range(1, SPEC_LAGS + 1))
        own = np.sqrt(var * np.clip(serial, 0.5, 2.0))
    blend = np.clip((ok.sum(0) - 60) / 120, 0, 1) * np.isfinite(own)
    full = member & (blend >= 1) & (np.nan_to_num(own) > 0)
    a = x[full]
    q = np.sqrt(cap[full])[:, None]
    coef = np.linalg.lstsq(a * q, np.log(own[full]) * q[:, 0], rcond=None)[0]
    model = np.exp(x @ coef)
    model *= np.average(own[full], weights=q[:, 0]) / np.average(model[full], weights=q[:, 0])
    out = np.where(member, blend * np.nan_to_num(own) + (1 - blend) * model, np.nan)
    where = np.flatnonzero(member)
    decile = np.minimum(np.argsort(np.argsort(cap[where])) * 10 // len(where), 9)
    for g in range(10):
        k = where[decile == g]
        mean = np.average(out[k], weights=cap[k])
        gap = np.abs(out[k] - mean)
        spread = np.sqrt(((out[k] - mean) ** 2).mean())
        with np.errstate(invalid="ignore"):
            pull = np.nan_to_num(SHRINK_Q * gap / (spread + SHRINK_Q * gap))
        out[k] = pull * mean + (1 - pull) * out[k]
    return out * multiplier


def _week(w, f, u, x, cap, member, days):
    """Dự báo thô của một tuần: (F chưa chỉnh, F đã bù véc-tơ riêng, biến động riêng)."""
    raw = factor_covariance(f)
    return raw, eigen_adjust(raw, days, np.random.default_rng(w)), specific_risk(u, x, cap, member)


class RiskModel:
    """at(tuần) -> (X, F ngày, biến động riêng ngày). Mỗi dự báo chỉ dùng lãi tới phiên cuối của tuần đó."""

    def __init__(self, d, f, last=None, jobs=6):
        """`last`: chỉ dự báo ngần ấy tuần cuối (chạy hằng ngày); 70 tuần là hơn 8 lần nửa đời của hệ số chế độ."""
        self.d, self.e = d, exposures(d, f)
        self.f, self.u, self.r2 = factor_returns(d, self.e)
        self.weeks, self.names = self.e.weeks, self.e.names
        done = np.cumsum(np.isfinite(self.f.to_numpy()).all(1))
        self.first = int(np.searchsorted(done[self.e.at], MIN_DAYS))
        if last:
            self.first = max(self.first, len(self.e.at) - last)
        self.factor, self.spec = {}, {}
        self._run(jobs)

    def _run(self, jobs):
        """Dự báo thô mỗi tuần, rồi hệ số chế độ biến động lấy từ sai số của các ngày đã qua."""
        f, u, e = self.f.to_numpy(), self.u.to_numpy(), self.e
        def job(w):
            t = e.at[w] + 1
            days = int(1 / (decay(min(t - e.at[0] - 1, 4 * CORR_HALF), CORR_HALF) ** 2).sum())
            return delayed(_week)(w, f[max(0, t - 4 * CORR_HALF):t], u[max(0, t - SPEC_WINDOW):t],
                                  e.x[w].astype(float), e.cap[w], e.member[w], days)
        weeks = range(self.first, len(e.at))
        done = Parallel(jobs, batch_size=8)(job(w) for w in weeks)
        fw, sw = [], []  # bình phương thiên lệch chéo theo ngày: nhân tố, phần riêng
        for w, (raw, adjusted, spec) in zip(weeks, done):
            t = e.at[w] + 1
            gain = [np.sqrt(decay(len(z), VRA_HALF) @ np.array(z)) if len(z) >= VRA_HALF else 1.0 for z in (fw, sw)]
            self.factor[w], self.spec[w] = adjusted * gain[0] ** 2, spec * gain[1]
            sd = np.sqrt(np.diag(raw))
            for day in range(t, e.at[w + 1] + 1 if w + 1 < len(e.at) else t):
                if np.isfinite(f[day]).all():
                    fw.append(float(np.mean((f[day] / sd) ** 2)))
                    k = np.isfinite(u[day]) & np.isfinite(spec)
                    sw.append(float(np.average(np.minimum((u[day, k] / spec[k]) ** 2, 100), weights=e.cap[w][k])))

    def at(self, w):
        return self.e.x[w].astype(float), self.factor[w], self.spec[w]

    def volatility(self, h, w, horizon=252):
        """Biến động dự báo của danh mục h [mã] tại tuần w."""
        x, f, s = self.at(w)
        b = h @ x
        return float(np.sqrt((b @ f @ b + (h ** 2 * np.nan_to_num(s) ** 2).sum()) * horizon))


def cached(d, f):
    """Bản nghiên cứu, dựng một lần."""
    from .base import CACHE
    path = CACHE / "risk.pkl"
    if path.exists():
        return pd.read_pickle(path)
    out = RiskModel(d, f)
    pd.to_pickle(out, path)
    return out
