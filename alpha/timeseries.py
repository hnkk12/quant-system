"""Chuỗi thời gian: OU, Kalman, cặp đồng tích hợp, trạng thái Markov, dự báo biến động. Hàm thuần, chỉ dùng quá khứ."""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen


def ou(x):
    """AR(1) của chuỗi x (mỗi cột một chuỗi): (chu kỳ nửa đời theo phiên, độ lệch so mức cân bằng / độ lệch chuẩn cân bằng).

    Không hồi quy về trung bình (b ngoài 0..1) thì trả NaN.
    """
    x = np.asarray(x, dtype=float)
    x = x[:, None] if x.ndim == 1 else x
    a, b = x[:-1], x[1:]
    am, bm = a.mean(0), b.mean(0)
    with np.errstate(all="ignore"):
        slope = ((a - am) * (b - bm)).sum(0) / ((a - am) ** 2).sum(0)
        slope = np.where((slope > 0) & (slope < 1), slope, np.nan)
        intercept = bm - slope * am
        noise = (b - intercept - slope * a).std(0, ddof=2)
        level, spread = intercept / (1 - slope), noise / np.sqrt(1 - slope ** 2)
        return -np.log(2) / np.log(slope), (x[-1] - level) / spread


def kalman_trend(logp, ratio=1e-8):
    """Mô hình mức + độ dốc (local linear trend). Trả độ dốc ngày ước lượng tại dòng cuối, từng cột.

    ratio: phương sai nhiễu độ dốc / nhiễu đo; 1e-8 ứng với trí nhớ khoảng 70-100 phiên. Hệ số lợi không phụ thuộc
    dữ liệu nên tính chung cho mọi mã.
    """
    y = np.asarray(logp, dtype=float)
    level, slope = y[0].copy(), np.zeros(y.shape[1])
    p = np.array([[1.0, 0.0], [0.0, 1e-4]])
    f = np.array([[1.0, 1.0], [0.0, 1.0]])
    for row in y[1:]:
        p = f @ p @ f.T
        p[1, 1] += ratio
        gain = p[:, 0] / (p[0, 0] + 1)
        p = p - np.outer(gain, p[0])
        guess = level + slope
        error = row - guess
        level, slope = guess + gain[0] * error, slope + gain[1] * error
    return slope


def kalman_hedge(y, x, delta=1e-5, start=None):
    """Hồi quy y = a + b x với a, b trôi theo thời gian. Trả (b dự báo, sai số dự báo chuẩn hóa) tại từng phiên."""
    state, noise = start if start is not None else (np.zeros(2), 1e-3)
    state, p = np.array(state, dtype=float), np.eye(2) * noise
    q = np.eye(2) * delta / (1 - delta) * noise
    beta, z = np.empty(len(y)), np.empty(len(y))
    for t in range(len(y)):
        h = np.array([1.0, x[t]])
        p = p + q
        s = h @ p @ h + noise
        error = y[t] - h @ state
        beta[t], z[t] = state[1], error / np.sqrt(s)
        k = p @ h / s
        state = state + k * error
        p = p - np.outer(k, h) @ p
    return beta, z


def find_pairs(logp, sectors, n=20, p_max=0.05, half_life=(5, 40)):
    """Cặp cùng ngành đạt cả Engle-Granger lẫn Johansen, có chu kỳ nửa đời hợp lý; lấy n cặp p nhỏ nhất."""
    found = []
    names = list(logp.columns)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if sectors.get(a) != sectors.get(b):
                    continue
                y, x = logp[a].to_numpy(), logp[b].to_numpy()
                beta, alpha = np.polyfit(x, y, 1)
                if not 0.2 < beta < 5:
                    continue
                spread = y - alpha - beta * x
                life = float(ou(spread)[0][0])
                if not half_life[0] <= life <= half_life[1]:
                    continue
                p = coint(y, x, maxlag=1, autolag=None)[1]
                if p >= p_max:
                    continue
                test = coint_johansen(np.column_stack([y, x]), 0, 1)
                if test.lr1[0] <= test.cvt[0, 1]:
                    continue
                found.append({"a": a, "b": b, "p": p, "half_life": life, "alpha": alpha, "beta": beta, "sd": spread.std()})
    return pd.DataFrame(found).sort_values("p").head(n) if found else pd.DataFrame()


def band(z, enter=2.0, leave=0.0, stop=4.0):
    """Vị thế trên spread: -1 khi z cao, +1 khi z thấp, đóng khi về `leave`, cắt khi quá `stop` (cắt xong không vào lại
    cho tới khi z về 0)."""
    side, blocked, out = 0, False, np.zeros(len(z))
    for t, v in enumerate(z):
        if side and (side * v >= -leave or abs(v) > stop):
            blocked, side = abs(v) > stop, 0
        elif not side and blocked and abs(v) < 0.5:
            blocked = False
        elif not side and not blocked and enter < abs(v) <= stop:
            side = -int(np.sign(v))
        out[t] = side
    return out


def markov_fit(returns, steps=200):
    """Hai trạng thái chuẩn (trung bình và độ lệch riêng), ước lượng bằng Baum-Welch. Trạng thái 0 là êm."""
    r = np.asarray(returns, dtype=float)
    sd = r.std()
    mean, dev = np.array([r.mean(), r.mean()]), np.array([0.6 * sd, 1.8 * sd])
    move = np.array([[0.97, 0.03], [0.08, 0.92]])
    old = -np.inf
    for _ in range(steps):
        dens = np.exp(-0.5 * ((r[:, None] - mean) / dev) ** 2) / dev
        a, scale = np.empty_like(dens), np.empty(len(r))
        prior = np.array([0.7, 0.3])
        for t in range(len(r)):
            a[t] = prior * dens[t]
            scale[t] = a[t].sum()
            a[t] /= scale[t]
            prior = a[t] @ move
        b = np.ones_like(dens)
        for t in range(len(r) - 2, -1, -1):
            b[t] = move @ (dens[t + 1] * b[t + 1]) / scale[t + 1]
        g = a * b
        pair = move * (a[:-1].T @ (dens[1:] * b[1:] / scale[1:, None]))
        move = pair / pair.sum(1, keepdims=True)
        total = g.sum(0)
        mean = (g * r[:, None]).sum(0) / total
        dev = np.sqrt((g * (r[:, None] - mean) ** 2).sum(0) / total)
        like = np.log(scale).sum()
        if like - old < 1e-4:
            break
        old = like
    order = np.argsort(dev)
    return mean[order], dev[order], move[np.ix_(order, order)]


def markov_filter(returns, params):
    """Xác suất kỳ TỚI ở trạng thái êm, sau khi thấy từng quan sát (không nhìn trước)."""
    mean, dev, move = params
    prior, out = np.array([0.7, 0.3]), np.empty(len(returns))
    for t, r in enumerate(np.asarray(returns, dtype=float)):
        post = prior * np.exp(-0.5 * ((r - mean) / dev) ** 2) / dev
        prior = post / post.sum() @ move
        out[t] = prior[0]
    return out
