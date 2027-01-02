"""Bước 1, phần dùng: lãi lỗ mỗi ngày đến từ thị trường, ngành, phong cách hay chọn mã."""
import numpy as np
import pandas as pd


def group_names(e):
    n = len(e.sectors)
    return ["thị trường"] + ["ngành"] * n + e.names[1 + n:] + ["chọn mã"]


def daily(d, model, book, weeks, minus=None):
    """Đóng góp mỗi ngày [ngày, nhân tố + chọn mã], cộng lại bằng lãi trước phí của danh mục (trừ `minus` nếu có).

    book, minus: {tuần: tỷ trọng sau quyết định}, trôi theo giá tới lần cân sau.
    """
    e, r = model.e, np.nan_to_num(d.ret.to_numpy(float))
    f = model.f.to_numpy()
    week_of = np.searchsorted(e.at, np.arange(len(r)), side="left") - 1
    rows, days = [], []
    for w in weeks:
        a = e.at[w] + 1
        b = min(e.at[w + 1] + 1 if w + 1 < len(e.at) else len(r) - 1, len(r) - 1)
        hs = [book[w].copy()] + ([minus[w].copy()] if minus is not None else [])
        for t in range(a + 1, b + 1):
            h = hs[0] - (hs[1] if len(hs) > 1 else 0)
            if np.isfinite(f[t]).all():
                part = (h @ e.x[week_of[t]].astype(float)) * f[t]
            else:
                part = np.zeros(f.shape[1])
            rows.append([*part, h @ r[t] - part.sum()])
            days.append(d.index[t])
            hs = [x * (1 + r[t]) / (1 + x @ r[t]) for x in hs]
    out = pd.DataFrame(rows, days)
    return out.T.groupby(np.array(group_names(e)), sort=False).sum().T


def yearly(parts, periods=252):
    """Đóng góp mỗi năm, độ lệch chuẩn năm và t của từng nguồn."""
    total = parts.sum(axis=1)
    var = total.var()
    return pd.DataFrame({"mỗi năm": parts.mean() * periods, "biến động": parts.std() * np.sqrt(periods),
                         "t": parts.mean() / parts.std() * np.sqrt(len(parts)),
                         "phần rủi ro": parts.apply(lambda x: x.cov(total)) / var})


def risk_split(h, x, f, s, e):
    """Phần rủi ro dự báo theo nguồn, cộng lại bằng 1; và biến động năm."""
    b = h @ x
    part = np.append(b * (f @ b), (h ** 2 * np.nan_to_num(s) ** 2).sum())
    total = part.sum()
    return pd.Series(part / total, group_names(e)).groupby(level=0, sort=False).sum(), float(np.sqrt(total * 252))
