"""Kiểm cả dây chuyền: cài lợi thế biết trước vào lãi ngày, bộ tối ưu và mô phỏng phải đổi nó thành lãi đúng cỡ; và lệch một tuần thì phải mất."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import base, risk_model, simulate
from .study import study_weeks


def _run(ic, late):
    d = base.load()
    model = risk_model.cached(d, base.fundamentals(d))
    e, weeks = model.e, study_weeks(model, "tìm")
    rng = np.random.default_rng(1)
    n = len(d.columns)
    score = np.zeros((len(e.at), n))
    noise = rng.standard_normal(n)
    r = d.ret.to_numpy(float).copy()
    shuffled = model.u.to_numpy(float).copy()
    for w in range(weeks[0] - 1, weeks[-1] + 2):
        noise = 0.9 * noise + np.sqrt(1 - 0.81) * rng.standard_normal(n)  # tín hiệu lâu phai
        k = e.member[w]
        s = np.where(k, noise, 0)
        score[w, k] = (s[k] - s[k].mean()) / s[k].std()
        for t in range(e.at[w] + 2, e.at[w + 1] + 2):
            # lãi giả: nhân tố thật + phần riêng đổi dấu ngẫu nhiên từng ngày + lợi thế cài vào
            sign = rng.choice([-1, 1], n)
            spec = np.nan_to_num(shuffled[t]) * sign
            r[t] = np.nan_to_num(r[t]) - np.nan_to_num(shuffled[t]) + spec + ic / np.sqrt(5) * np.nan_to_num(model.spec[w]) * score[w]
    d.ret = pd.DataFrame(r, d.index, d.columns)
    if late:
        score = np.roll(score, -late, axis=0)
    path, *_ = simulate.long_short(d, model, score, weeks)
    out = simulate.summary(path)
    gross = path["ret"] + path["fee"] + path["borrow"]
    return ic, late, gross.mean() / gross.std() * 252 ** 0.5, out["sharpe"], out["vol"], out["turnover_year"]


if __name__ == "__main__":
    rows = Parallel(4)(delayed(_run)(*a) for a in ((0.0, 0), (0.01, 0), (0.02, 0), (0.04, 0)))
    t = pd.DataFrame(rows, columns=["ic_tuan", "lech", "sharpe_truoc_phi", "sharpe", "vol", "quay_vong"])
    t.to_csv(base.OUT / "day_chuyen.csv", index=False, float_format="%.4f")
    print(t.round(3).to_string(index=False))
