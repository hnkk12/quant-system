"""M2. Từ hàng trăm tín hiệu thô tới một điểm mỗi mã.

Tín hiệu -> hạng trong thành viên -> khử ngành, beta, cỡ -> danh mục mua/bán khống tổng hai phía bằng 1.
Lãi tuần của các danh mục đó là "chuỗi alpha"; năm cách gộp học tỷ trọng chỉ từ chuỗi của quá khứ.
"""
import numpy as np
import pandas as pd

from . import base, signals

REFIT, MIN_TRAIN, SMOOTH = 13, 100, 4
WINDOW_C5 = 104
METHODS = ("C1", "C2", "C3", "C4", "C5")
MIN_COVER = 0.30


def neutral_basis(e, w):
    """Cơ sở trực chuẩn của ngành + beta + cỡ trên các mã tính được của tuần w."""
    k = e.member[w]
    n = len(e.sectors)
    x = e.x[w][k].astype(float)
    a = np.column_stack([x[:, 1:1 + n][:, x[:, 1:1 + n].any(0)], x[:, e.names.index("beta")], x[:, e.names.index("size")]])
    return np.linalg.qr(a)[0]


def neutralize(raw, e, w):
    """raw [tín hiệu, mã] -> danh mục [tín hiệu, mã] đã khử, tổng trị tuyệt đối 1; thiếu quá nhiều mã thì 0."""
    k = e.member[w]
    v = pd.DataFrame(raw[:, k])
    has = v.notna().mean(axis=1).to_numpy() >= MIN_COVER
    z = v.rank(axis=1).to_numpy()
    count = np.maximum(np.isfinite(z).sum(1, keepdims=True), 1)
    z = np.nan_to_num((z - 0.5) / count - 0.5)
    q = neutral_basis(e, w)
    z = z - (z @ q) @ q.T
    size = np.abs(z).sum(1, keepdims=True)
    out = np.zeros(raw.shape, np.float32)
    out[:, k] = np.where(has[:, None] & (size > 1e-6), z / np.maximum(size, 1e-6), 0)
    return out


def forward_returns(d, at):
    """Lãi từ đóng cửa t+1 tới đóng cửa (tuần sau)+1, [tuần, mã]. Mã rời sàn giữa chừng: tính tới giá cuối."""
    r = np.nan_to_num(d.ret.to_numpy(float))
    level = np.vstack([np.zeros(r.shape[1]), np.log1p(np.clip(r, -0.99, None)).cumsum(0)])
    out = np.full((len(at), r.shape[1]), np.nan)
    for w in range(len(at) - 1):
        a, b = at[w] + 1, at[w + 1] + 1
        if b < len(r):
            out[w] = np.expm1(level[b + 1] - level[a + 1])
    return out


def streams(z, fwd):
    """Lãi tuần của từng danh mục tín hiệu [tuần, tín hiệu]; tín hiệu chưa có số liệu là NaN."""
    out = np.einsum("wkn,wn->wk", z, np.nan_to_num(fwd))
    out[~z.any(2)] = np.nan
    out[~np.isfinite(fwd).any(1)] = np.nan
    return out


def _filled(s):
    ok = np.isfinite(s)
    return np.where(ok, s, 0.0), ok


def _moments(s):
    x, ok = _filled(s)
    n = np.maximum(ok.sum(0), 1)
    mean = x.sum(0) / n
    sd = np.sqrt((np.where(ok, x - mean, 0) ** 2).sum(0) / np.maximum(n - 1, 1))
    good = (ok.sum(0) >= 52) & (sd > 0)
    return mean, np.where(good, sd, np.nan), n, good


def c1(s, families):
    good = _moments(s)[3]
    return good.astype(float)


def c2(s, families):
    good = _moments(s)[3]
    w = np.zeros(len(families))
    for f in np.unique(families):
        k = (families == f) & good
        if k.any():
            w[k] = 1 / k.sum()
    return w


def c3(s, families):
    """Lãi/độ lệch chuẩn từng tín hiệu ~ N(0, tau2): co về 0 theo mức nhiễu, chia cho độ lệch chuẩn."""
    mean, sd, n, good = _moments(s)
    sr = np.where(good, mean / sd, 0)
    noise = 1 / n
    tau2 = max(np.mean(sr[good] ** 2 - noise[good]), 0.0) if good.any() else 0.0
    if tau2 == 0:
        return np.zeros(len(families))
    return np.where(good, sr * tau2 / (tau2 + noise) / np.where(good, sd, 1), 0)


def _ridge(mean, cov, gamma):
    return np.linalg.solve(cov + gamma * np.eye(len(cov)), mean)


def c4(s, families, folds=3):
    """b = (Σ + γI)^-1 μ trên chuỗi đã chuẩn hóa. γ = tr(Σ)/(κ² T), κ chọn bằng R2 ngoài khúc (KNS 2020)."""
    _, sd, _, good = _moments(s)
    x = np.nan_to_num(s[:, good] / sd[good])
    total = len(x)
    grid = [np.trace(np.cov(x.T)) / (k ** 2 * total) for k in (0.02, 0.04, 0.08, 0.15, 0.3, 0.6)]
    loss = np.zeros(len(grid))
    for held in np.array_split(np.arange(total), folds):
        rest = np.setdiff1d(np.arange(total), held)
        mean, cov = x[rest].mean(0), np.cov(x[rest].T)
        m_out, c_out = x[held].mean(0), np.cov(x[held].T)
        for j, g in enumerate(grid):
            e = m_out - c_out @ _ridge(mean, cov, g)
            loss[j] += e @ e / (m_out @ m_out)
    out = np.zeros(len(families))
    out[good] = _ridge(x.mean(0), np.cov(x.T), grid[int(loss.argmin())]) / sd[good]
    return out


def c5(s, families):
    """Kakushadze: hồi quy lãi kỳ vọng chuẩn hóa lên chuỗi đã khử trung bình hai chiều, tỷ trọng = phần dư / sd."""
    s = s[-WINDOW_C5:]
    mean, sd, _, good = _moments(s)
    y = np.nan_to_num(s[:, good] / sd[good]).T
    y = y - y.mean(1, keepdims=True)
    y = (y - y.mean(0, keepdims=True))[:, :-1]
    q, r = np.linalg.qr(y)
    q = q[:, np.abs(np.diag(r)) > 1e-8]
    target = mean[good] / sd[good]
    rest = target - q @ (q.T @ target)
    out = np.zeros(len(families))
    out[good] = rest / sd[good]
    return out


RULES = {"C1": c1, "C2": c2, "C3": c3, "C4": c4, "C5": c5}


def weights(s, families, method, start):
    """[tuần, tín hiệu]. Tuần w dùng chuỗi có lãi KẾT THÚC trước khi tuần w phát tín hiệu: các dòng < w-1."""
    out = np.zeros(s.shape)
    w = None
    for t in range(start, len(s)):
        if w is None or (t - start) % REFIT == 0:
            w = RULES[method](s[:max(t - 1, 0)], families)
            size = np.abs(w).sum()
            w = w / size if size > 0 else w
        out[t] = w
    return out


def scores(z, w):
    """Điểm cuối [tuần, mã]: tổng có trọng số, trung bình SMOOTH tuần, chuẩn hóa về độ lệch chuẩn 1 mỗi tuần."""
    raw = np.einsum("wkn,wk->wn", z, w)
    out = np.zeros(raw.shape)
    for t in range(len(raw)):
        a = raw[max(0, t - SMOOTH + 1):t + 1].mean(0)
        live = raw[t] != 0
        sd = a[live].std() if live.any() else 0
        if sd > 0:
            out[t, live] = np.clip((a[live] - a[live].mean()) / sd, -3, 3)
    return out


def effective_number(s):
    """Số tín hiệu độc lập tương đương và tương quan cặp trung bình, trung vị của các chuỗi."""
    x = pd.DataFrame(s).dropna(axis=1, thresh=int(len(s) * 0.7))
    c = x.corr().fillna(0).to_numpy()
    v = np.linalg.eigvalsh(c)
    pair = c[np.triu_indices(len(c), 1)]
    return {"signals": x.shape[1], "effective": float(v.sum() ** 2 / (v ** 2).sum()), "corr_mean": float(pair.mean()),
            "corr_median": float(np.median(pair)), "abs_corr_mean": float(np.abs(pair).mean())}


def ic(score, fwd, member):
    """Tương quan hạng mỗi tuần giữa điểm và lãi sau đó."""
    out = np.full(len(score), np.nan)
    for t in range(len(score)):
        k = member[t] & (score[t] != 0) & np.isfinite(fwd[t])
        if k.sum() > 100:
            out[t] = np.corrcoef(pd.Series(score[t, k]).rank(), pd.Series(fwd[t, k]).rank())[0, 1]
    return out


def panel(d, fund, model, last=None):
    """(khóa, z[tuần, tín hiệu, mã], lãi tuần sau). Lưu đệm cho nghiên cứu. `last`: chỉ tính ngần ấy tuần cuối."""
    path = base.CACHE / "z.npy"
    if not d.live and path.exists():
        return pd.read_pickle(base.CACHE / "keys.pkl"), np.load(path, mmap_mode="r"), np.load(base.CACHE / "fwd.npy")
    first = max(0, len(d.weeks) - last) if last else 0
    keys, raw = signals.build(d, fund, model.u, d.weeks[first:])
    z = np.stack([neutralize(raw[:, w - first], model.e, w) for w in range(first, len(d.weeks))])
    fwd = forward_returns(d, model.e.at)[first:]
    if not d.live:
        pd.to_pickle(keys, base.CACHE / "keys.pkl")
        np.save(path, z)
        np.save(base.CACHE / "fwd.npy", fwd)
    return keys, z, fwd


if __name__ == "__main__":
    import time

    from .risk_model import cached
    t = time.time()
    d = base.load()
    fund = base.fundamentals(d)
    keys, z, fwd = panel(d, fund, cached(d, fund))
    print(z.shape, f"{time.time() - t:.0f}s")
    print(pd.Series([k[0] for k in keys]).value_counts().to_string())
    s = streams(z, fwd)
    print(effective_number(s[:416]))
    cover = pd.DataFrame(np.isfinite(s), d.weeks, [k[1] for k in keys]).groupby(d.weeks.year).mean()
    print("tín hiệu thiếu sau 2013:", [c for c in cover if cover[c].loc[2014:2024].min() < 0.9])
