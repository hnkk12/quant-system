"""Phép thử giả bắt buộc trước khi chạy thật: xáo lãi giữa các mã (không có gì để tìm) và cài lợi thế yếu vào 60 tín hiệu."""
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import base, combine

SEEDS, PLANTED, TARGET_IC = 12, 60, 0.02
START = pd.Timestamp("2013-01-01")


def fake_returns(fwd, member, z, seed, plant):
    """Xáo lãi trong từng tuần; `plant`: cộng thêm phần đi theo trung bình của 60 tín hiệu chọn ngẫu nhiên."""
    rng = np.random.default_rng(seed)
    out = np.full(fwd.shape, np.nan)
    pick = rng.choice(z.shape[1], PLANTED, replace=False)
    for w in range(len(fwd)):
        k = np.flatnonzero(member[w] & np.isfinite(fwd[w]))
        if not len(k):
            continue
        v = rng.permutation(fwd[w, k])
        if plant:
            s = z[w][pick][:, k].astype(float).sum(0)
            sd = s.std()
            if sd > 0:
                v = v + TARGET_IC * v.std() * (s - s.mean()) / sd
        out[w, k] = v
    return out


def _one(seed, plant, keys):
    z, fwd = np.load(base.CACHE / "z.npy", mmap_mode="r"), np.load(base.CACHE / "fwd.npy")
    member, weeks = np.load(base.CACHE / "member.npy"), pd.read_pickle(base.CACHE / "weeks.pkl")
    f = fake_returns(fwd, member, z, seed, plant)
    s = combine.streams(z, f)
    start = int(weeks.searchsorted(START))
    families = np.array([k[0] for k in keys])
    rows = []
    for method in combine.METHODS:
        score = combine.scores(z, combine.weights(s, families, method, start))
        value = combine.ic(score, f, member)[start:]
        value = value[np.isfinite(value)]
        rows.append((seed, "cài" if plant else "xáo", method, value.mean(), value.mean() / value.std() * np.sqrt(len(value))))
    return rows


def run():
    keys = pd.read_pickle(base.CACHE / "keys.pkl")
    jobs = [(s, p) for p in (False, True) for s in range(SEEDS)]
    rows = Parallel(4)(delayed(_one)(s, p, keys) for s, p in jobs)
    t = pd.DataFrame([x for r in rows for x in r], columns=["seed", "world", "method", "ic", "t"])
    t.to_csv(base.OUT / "phep_thu_gia.csv", index=False, float_format="%.5f")
    g = t.groupby(["world", "method"])
    print(pd.DataFrame({"ic": g["ic"].mean(), "ic_sd": g["ic"].std(), "t": g["t"].mean(),
                        "|t|>2": g["t"].apply(lambda x: (x.abs() > 2).mean())}).round(4).to_string())


if __name__ == "__main__":
    sys.exit(run())
